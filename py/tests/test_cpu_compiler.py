"""Native compiler policy, persistent cache identity and ordered sums."""
import ctypes as ct
import json
import shutil
import sys

import numpy as np
import pytest

from polygrad import Runtime, _ffi
from polygrad.helpers import Context


@pytest.fixture
def compiler(monkeypatch, tmp_path):
    clang = shutil.which('clang')
    if clang is None:
        pytest.skip('ordered CPU reductions require Clang')
    monkeypatch.setenv('CC', clang)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    monkeypatch.setenv('POLY_CACHE', '1')
    lib = _ffi.get_lib()
    lib.poly_compile_c.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.poly_compile_c.restype = ct.c_void_p
    lib.poly_program_call.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int]
    lib.poly_program_destroy.argtypes = [ct.c_void_p]
    return lib, clang


def call(lib, source, arrays):
    program = lib.poly_compile_c(source.encode(), b'ordered_test')
    assert program, 'native compilation failed'
    try:
        args = (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
        lib.poly_program_call(program, args, len(arrays))
    finally:
        lib.poly_program_destroy(program)


def test_ordered_compiler_arguments_and_persistent_cache(compiler, monkeypatch, tmp_path):
    lib, clang = compiler
    log = tmp_path / 'argv.jsonl'
    wrapper = tmp_path / 'compiler'
    # Encode the observed driver option in the compiled output. The C source
    # stays identical across toggles, so a wrong cache hit is visible too.
    wrapper.write_text(f'''#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
with open({str(log)!r}, 'a') as f: f.write(json.dumps(args) + '\\n')
ordered = int('-force-ordered-reductions' in args)
os.execv({clang!r}, [{clang!r}, *args, '-DORDERED_TEST=' + str(ordered)])
''')
    wrapper.chmod(0o755)
    monkeypatch.setenv('CC', str(wrapper))
    source = 'void ordered_test_call(void **args) { *(int *)args[0] = ORDERED_TEST; }'
    for enabled in [None, 0, 1, 0, 1]:
        if enabled is None:
            monkeypatch.delenv('POLY_CPU_ORDERED_REDUCTIONS', raising=False)
        else:
            monkeypatch.setenv('POLY_CPU_ORDERED_REDUCTIONS', str(enabled))
        out = np.array([-1], dtype=np.int32)
        call(lib, source, [out])
        assert out[0] == (enabled or 0)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2, 'each compiler policy should compile once then hit disk cache'
    assert '-force-ordered-reductions' not in rows[0]
    pos = rows[1].index('-force-ordered-reductions')
    assert rows[1][pos - 1] == '-mllvm'


@pytest.mark.parametrize('dtype,ctype,large', [(np.float32, 'float', 2**24),
                                               (np.float64, 'double', 2**53)])
def test_ordered_reductions_preserve_serial_sum_and_tails(compiler, monkeypatch, dtype, ctype, large):
    lib, _ = compiler
    source = f'''void ordered_test_call(void **args) {{
      {ctype} *out = args[0], *x = args[1]; int n = *(int *)args[2];
      {ctype} sum = 0;
      for (int i = 0; i < n; i++) sum = sum + x[i];
      *out = sum;
    }}'''
    fixtures = [np.resize(np.array([large, 1, -large, 1], dtype=dtype), n)
                for n in [0, 1, 3, 7, 16, 1025]]
    fixtures += [np.array(v, dtype=dtype) for v in [[-0.0], [np.inf, 1], [-np.inf],
                                                  [np.inf, -np.inf], [np.nan, 1]]]
    outputs = []
    for enabled in [0, 1]:
        monkeypatch.setenv('POLY_CPU_ORDERED_REDUCTIONS', str(enabled))
        values = []
        for data in fixtures:
            out = np.zeros(1, dtype=dtype)
            call(lib, source, [out, data, np.array([data.size], dtype=np.int32)])
            values.append(out[0])
        outputs.append(np.array(values, dtype=dtype))
    finite = ~np.isnan(outputs[0])
    assert np.array_equal(np.isnan(outputs[0]), np.isnan(outputs[1]))
    assert outputs[0][finite].tobytes() == outputs[1][finite].tobytes()
    assert outputs[1][4] == 1, 'the cancellation fixture must retain serial addition'


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ordered", [False, True])
def test_static_tuning_preserves_vectorizable_loops(compiler, monkeypatch, capfd, dtype, ordered):
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", str(int(ordered)))
    monkeypatch.setenv("NUM_CPU_THREADS", "1")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    rng = np.random.default_rng(19)
    a = rng.uniform(-0.2, 0.2, (12, 1024)).astype(dtype)
    b = rng.uniform(-0.2, 0.2, (1024,)).astype(dtype)
    with Context(BEAM=0, POLY_TUNE=-1, NOOPT=0), Runtime(device="CPU", partition="cost") as rt:
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        capfd.readouterr()
        before = rt.GlobalCounters.kernel_count
        out = (x - y).exp().sum(-1).numpy()
        diagnostics = capfd.readouterr().err
        assert rt.GlobalCounters.kernel_count - before == (1 if ordered else 2)
        assert ("TUNE_STATIC: opts=[]" in diagnostics) == (ordered or dtype == np.float32)
        assert "TUNE_SEARCH:" not in diagnostics
        ref = np.exp((a - b).astype(np.float64)).sum(-1)
        np.testing.assert_allclose(out, ref, rtol=3e-6 if dtype == np.float32 else 1e-12)


def test_static_tuning_reaches_scaled_sums(compiler, monkeypatch, capfd):
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", "1")
    monkeypatch.setenv("NUM_CPU_THREADS", "1")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    a = np.random.default_rng(23).uniform(0.5, 1.5, (8, 1024)).astype(np.float32)
    with Context(BEAM=0, POLY_TUNE=-1, NOOPT=0), Runtime(device="CPU", partition="cost") as rt:
        x = rt.Tensor(a).realize()
        capfd.readouterr()
        before = rt.GlobalCounters.kernel_count
        out = (x + 1).log().sum(-1).numpy()
        assert rt.GlobalCounters.kernel_count - before == 1
        assert "TUNE_STATIC: opts=[]" in capfd.readouterr().err
        np.testing.assert_allclose(out, np.log1p(a.astype(np.float64)).sum(-1), rtol=3e-6)


@pytest.mark.parametrize("cc", ["gcc", None])
def test_partition_without_explicit_clang_keeps_single_use_map_fused(compiler, monkeypatch, cc):
    if cc is None:
        monkeypatch.delenv("CC", raising=False)
    else:
        gcc = shutil.which(cc)
        if not gcc:
            pytest.skip("GCC required to check its reduction schedule")
        monkeypatch.setenv("CC", gcc)
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", "0")
    a = np.random.default_rng(42).uniform(1., 2., (8, 1024)).astype(np.float32)
    with Context(BEAM=0, POLY_TUNE=0, NOOPT=0), Runtime(device="CPU", partition="cost") as rt:
        x = rt.Tensor(a).realize()
        before = rt.GlobalCounters.kernel_count
        out = x.log().sum(-1).numpy()
        assert rt.GlobalCounters.kernel_count - before == 1
        np.testing.assert_allclose(out, np.log(a.astype(np.float64)).sum(-1), rtol=3e-6)


def test_static_tuning_leaves_gcc_pointwise_loops_alone(compiler, monkeypatch, capfd):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC required to check its pointwise schedule")
    monkeypatch.setenv("CC", gcc)
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", "0")
    monkeypatch.setenv("NUM_CPU_THREADS", "1")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    rng = np.random.default_rng(17)
    a = rng.uniform(-0.2, 0.2, (8, 512)).astype(np.float32)
    b = rng.uniform(-0.2, 0.2, (512,)).astype(np.float32)
    with Context(BEAM=0, POLY_TUNE=-1, NOOPT=0), Runtime(device="CPU") as rt:
        x, y = rt.Tensor(a).realize(), rt.Tensor(b).realize()
        capfd.readouterr()
        out = (x - y).exp().numpy()
        assert "TUNE_STATIC:" not in capfd.readouterr().err
        np.testing.assert_allclose(out, np.exp(a - b), rtol=3e-6)


def test_static_tuning_depends_on_runtime_compiler(compiler, monkeypatch, capfd):
    _, clang = compiler
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC required to check its matrix schedule")
    monkeypatch.setenv("POLY_CPU_ORDERED_REDUCTIONS", "0")
    monkeypatch.setenv("NUM_CPU_THREADS", "1")
    monkeypatch.setenv("BEAM_DEBUG", "2")
    a = np.random.default_rng(17).normal(size=(32, 32)).astype(np.float32)
    with Context(BEAM=0, POLY_TUNE=-1, NOOPT=0), Runtime(device="CPU") as rt:
        x, y = rt.Tensor(a).realize(), rt.Tensor(a.copy()).realize()
        for cc in (gcc, clang):
            monkeypatch.setenv("CC", cc)
            capfd.readouterr()
            out = (x @ y).numpy()
            assert ("TUNE_STATIC:" in capfd.readouterr().err) == (cc == clang)
            np.testing.assert_allclose(out, a @ a, rtol=2e-5, atol=2e-5)


def test_ordered_reductions_reject_unsupported_compiler(compiler, monkeypatch, capfd):
    lib, _ = compiler
    gcc = shutil.which('gcc')
    if gcc is None:
        pytest.skip('GCC required for unsupported-compiler check')
    monkeypatch.setenv('CC', gcc)
    monkeypatch.setenv('POLY_CPU_ORDERED_REDUCTIONS', '1')
    program = lib.poly_compile_c(b'void ordered_test_call(void **args) {}', b'ordered_test')
    if program:
        lib.poly_program_destroy(program)
    assert not program
    assert 'POLY_CPU_ORDERED_REDUCTIONS' in capfd.readouterr().err
