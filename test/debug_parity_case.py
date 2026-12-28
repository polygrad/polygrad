"""CPU square/SGD fixture for debug_parity.py; each invocation is isolated.

Graph collection uses production scheduling/compilation APIs in a separate
process from the uninstrumented Tensor.numpy()/Optimizer.step() trace. It does
not claim to observe every rewrite pass or backend. No reference is modified.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

import tensor_graph_cases as graph

ROOT = Path(__file__).resolve().parents[1]
Tensor, ENGINE = graph.Tensor, graph.ENGINE


def kernel_argument(node):
    if graph.op_name(node) != 'SINK':
        return graph.normalize_arg(node, graph.node_arg(node))
    # Kernel names are renderer-generated identifiers. Keep all other fields,
    # including estimates; a scalar acquiring optimization options fails closed.
    if ENGINE == 'tinygrad':
        info = node.arg
        assert info.kernel and not info.applied_opts
        assert info.optimized == (info.estimates is not None)
        assert info.opts_to_apply in (None, ())
        estimates = None if info.estimates is None else [info.estimates.ops, info.estimates.lds, info.estimates.mem]
        assert estimates is None or all(isinstance(v, int) for v in estimates)
        return dict(axis_types=[], applied_opts=[], opts_to_apply=None if info.opts_to_apply is None else [],
                    dont_use_locals=False, beam=info.beam, estimates=estimates)
    fields = (ctypes.c_int64 * 7)()
    assert bridge.test_debug_kernel_info(node.raw, fields) == 0, 'unsupported KernelInfo metadata'
    return dict(axis_types=[], applied_opts=[], opts_to_apply=[] if fields[1] else None,
                dont_use_locals=bool(fields[0]), beam=fields[2], estimates=list(fields[4:]) if fields[3] else None)


def capture(tensor, phase):
    if ENGINE == 'tinygrad':
        # Export replaces live roots. Run the same compiled calls with their
        # externs before reading the result, as Tensor.realize does.
        import ir_backport
        from tinygrad.codegen import create_linear
        from tinygrad import Device
        ir_backport.require_abi(json.loads((ROOT / "test/fixtures/parity_divergences.json").read_text()))
        fn, externs = tensor.export()
        assert not any(u.is_bound_var for u in externs)
        linear, compiled = create_linear(fn), Tensor.compile(fn)
    else:
        from polygrad.uop.ops import UOp
        lib, ctx = graph._ffi._lib, tensor._ctx
        roots = (ctypes.c_void_p * 1)(tensor.uop_physical.raw)
        replacements = (ctypes.c_void_p * 1)()
        variables, count = ctypes.c_void_p(), ctypes.c_int()
        raw = lib.poly_linear_with_vars(ctx, roots, 1, replacements, ctypes.byref(variables), ctypes.byref(count))
        try:
            assert raw and count.value == 0
            linear = UOp(ctx, raw)  # Own roots across later collection safe points.
        finally:
            free(variables)
        compiled = UOp(ctx, lib.poly_compile_linear(ctx, linear.raw, -1))
        assert compiled.raw
    assert len(linear.src) == len(compiled.src)
    kernels = []
    for call, compiled_call in zip(linear.src, compiled.src):
        # v0.15 represents the LR upload as a cross-device STORE.
        if ENGINE == 'tinygrad' and graph.op_name(call.src[0]) == 'STORE':
            dst, src = call.src[0].src
            assert phase == 'update' and (dst.device, src.device) == ('CPU', 'PYTHON')
            continue
        if graph.op_name(call.src[0]) == 'COPY':
            continue
        assert graph.op_name(call.src[0]) == 'SINK'
        program = compiled_call.src[0]
        assert graph.op_name(program) == 'PROGRAM'
        if ENGINE == 'tinygrad':
            program = ir_backport.before_packing(call.src[0], Device["CPU"].renderer, program)
        lowered = next(s for s in program.src if graph.op_name(s) == 'LINEAR')
        kernels.append({stage: graph.canonical_graph(root, kernel_argument) for stage, root in (
            ('scheduled', call.src[0]), ('rewritten', program.src[0]), ('linear', lowered))})
        if os.getenv('DEBUG_PARITY_LINEARIZE'):
            print(f'LINEARIZE_BEGIN {phase}', flush=True)
            if ENGINE == 'tinygrad':
                from tinygrad.codegen.late.linearizer import linearize
                sequence = linearize(program.src[0])
            else:
                count = ctypes.c_int()
                lib.poly_linearize.argtypes = [ptr, ptr, ctypes.POINTER(ctypes.c_int)]
                lib.poly_linearize.restype = ctypes.POINTER(ptr)
                raw = lib.poly_linearize(ctx, program.src[0].raw, ctypes.byref(count))
                assert raw and count.value > 0
                try:
                    sequence = [UOp(ctx, raw[i]) for i in range(count.value)]
                finally:
                    free(raw)
            kernels[-1]['linearized'] = [graph.op_name(u) for u in sequence]
            print(f'LINEARIZE_END {phase}', flush=True)
    assert len(kernels) == 1, f'expected one compute kernel, got {len(kernels)}'
    execute = (lambda: Tensor.run(compiled, externs)) if ENGINE == 'tinygrad' else tensor.realize
    return kernels[0], execute


def run(mode):
    if ENGINE == 'tinygrad':
        from tinygrad import GlobalCounters
    else:
        from polygrad import GlobalCounters
    x = Tensor([3.0], dtype='float32', device='CPU').reshape(()).realize()
    opt = graph.SGD([x], lr=0.1, fused=False)
    # The locked pin rejects scalar assignment from its default shape-(1,) LR.
    # Apply the same explicit shape in both lanes. PG-DIV-073 and the frontend
    # suites separately cover Polygrad's backported default-LR behavior.
    opt.lr = opt.lr.reshape(())
    package = 'tinygrad' if ENGINE == 'tinygrad' else 'polygrad'
    loaded = Path(sys.modules[package].__file__).resolve()
    expected = (ROOT / ('references/tinygrad_latest/tinygrad' if ENGINE == 'tinygrad' else 'py/polygrad')).resolve()
    assert loaded.parent == expected, f'wrong frontend: {loaded}'
    provenance = {'frontend': str(loaded)}
    if ENGINE == 'polygrad':
        library = Path(graph._ffi._lib._name).resolve()
        assert library == (ROOT / 'build/libpolygrad.so').resolve(), f'wrong library: {library}'
        provenance['library'] = str(library)
    result = {'graphs': {}, 'counters': {}, 'provenance': provenance}

    def phase(name, action):
        print(f'DEBUG_PARITY_BEGIN {name}', flush=True)
        before = GlobalCounters.kernel_count
        value = action()
        result['counters'][name] = GlobalCounters.kernel_count - before
        print(f'DEBUG_PARITY_END {name}', flush=True)
        return value

    with graph.training_context():
        opt.zero_grad()
        before = GlobalCounters.kernel_count
        y = x ** 2
        y.backward()
        result['counters']['build'] = GlobalCounters.kernel_count - before
        def read(name, tensor):
            if mode == 'graphs':
                result['graphs'][name], execute = capture(tensor, name)
                phase(name, execute)
                return float(tensor.numpy())
            return phase(name, lambda: float(tensor.numpy()))

        y_value = read('forward', y)
        gradient = read('backward', x.grad)
        if mode == 'graphs':
            scheduled = opt.schedule_step()
            assert len(scheduled) == 1
            result['graphs']['update'], execute = capture(scheduled[0], 'update')
            phase('update', execute)
        else:
            phase('update', opt.step)
    result['values'] = [y_value, gradient, float(x.numpy())]
    print('DEBUG_PARITY_RESULT ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('trace', 'graphs'), required=True)
    args = parser.parse_args()
    if ENGINE == 'polygrad':
        lib = graph._ffi._lib
        ptr = ctypes.c_void_p
        lib.poly_linear_with_vars.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.c_int, ctypes.POINTER(ptr),
                                              ctypes.POINTER(ptr), ctypes.POINTER(ctypes.c_int)]
        lib.poly_linear_with_vars.restype = ptr
        lib.poly_compile_linear.argtypes = [ptr, ptr, ctypes.c_int]
        lib.poly_compile_linear.restype = ptr
        free = ctypes.CDLL(None).free
        free.argtypes = [ptr]
        bridge = ctypes.CDLL(str(ROOT / 'build/debug_parity_bridge.so'))
        bridge.test_debug_kernel_info.argtypes = [ptr, ctypes.POINTER(ctypes.c_int64)]
        bridge.test_debug_kernel_info.restype = ctypes.c_int
    run(args.mode)
