"""Public raw graph construction, inspection and ownership."""

import gc

import pytest

from polygrad import Tensor, UOp, collect, create, dtypes
from polygrad.uop import Ops
from polygrad.uop.ops import AxisType, KernelInfo


def test_public_uop_identity_and_traversal():
    three, two = UOp.const(b=3), UOp.const(value=2)
    a = three.alu(Ops.ADD, two)
    assert a.op is Ops.ADD and a.arg is None
    assert a.shape == a.max_shape == () and a.ndim == 0
    assert a.src == (three, two) and a.src[0].val == 3
    assert list((a*a).toposort()) == [three, two, a, a*a]
    assert list((a*a).toposort(gate=lambda u: u != a)) == [a*a]
    assert a.key == (three + two).key and len(a.key) == 32
    assert UOp.const(2**81).val == 2**81
    assert UOp.const(-0.).key != UOp.const(0.).key
    with pytest.raises(ValueError):
        three.alu(Ops.ADD)
    with pytest.raises(ValueError):
        three.alu(Ops.STORE, two)


def test_uop_boundaries_and_index_metadata():
    i = UOp.range(4, axis_id=3, axis_type=AxisType.LOOP)
    assert i.get_idx() is i and i.get_valid().val is True
    assert UOp.cconst(3, dtypes.int32).src == (UOp.const(3),)


@pytest.mark.parametrize("op, expected", [(Ops.ADD, [2, 15]), (Ops.MUL, [-6, 120]), (Ops.MAX, [3, 6])])
def test_custom_kernel_reduce_arg(op, expected):
    def kernel(out, a):
        i, k = UOp.range(2, 0, AxisType.WEAK), UOp.range(3, 1, AxisType.WEAK)
        value = a[i, k]
        reduced = value.reduce(k, arg=op)
        assert reduced.op is Ops.REDUCE and reduced.arg == (op, 0)
        assert reduced == value.reduce(k, arg=reduced.arg) == value.reduce(k, op=op.name)
        if op is Ops.ADD:
            assert reduced == value.reduce(k) == value.sum(k)
        return out[i].store(reduced).end(i).sink(arg=KernelInfo(name="row_reduce"))

    x = Tensor([[1., -2., 3.], [4., 5., 6.]])
    out = Tensor.empty(2).custom_kernel(x, fxn=kernel)[0]
    assert out.numpy().tolist() == expected


def test_reduce_arg_ranges_and_errors():
    i, j = UOp.range(3, 0), UOp.range(4, 1)
    x = (i + j).cast(dtypes.int32)
    for op in (Ops.ADD, Ops.MUL, Ops.MAX, Ops.AND, Ops.OR):
        assert x.reduce(i, j, arg=op) == x.reduce(i, j, op=op.name)
    with pytest.raises(TypeError, match="only one"):
        x.reduce(i, arg=Ops.ADD, op="MAX")
    for invalid in ("ADD", int(Ops.ADD), (), (Ops.ADD,), (Ops.ADD, False)):
        with pytest.raises(TypeError):
            x.reduce(i, arg=invalid)
    with pytest.raises(NotImplementedError, match="explicit ranges"):
        x.reduce(i, arg=(Ops.ADD, 1))
    with pytest.raises(ValueError):
        x.reduce(i, arg=Ops.SUB)
    with pytest.raises(ValueError):
        x.reduce(arg=Ops.ADD)


def test_large_integer_arguments_are_not_narrowed_by_ctypes():
    value = 2**81
    assert UOp.const(value).replace(arg=-value).val == -value
    assert UOp.const(value, dtype=dtypes.weakint).val == value
    assert UOp.const(2**64-1, dtype=dtypes.uint64).val == 2**64-1
    assert (UOp.const(1) + value).src[1].val == value


def test_replace_substitute_and_simplify():
    a, b = UOp.const(2), UOp.const(3)
    expr = a + b
    assert expr.replace() is expr
    assert expr.replace(src=(a, a)).ssimplify() == 4
    assert expr.replace(op=Ops.MUL).ssimplify() == 6
    assert expr.substitute({a: b}).simplify().val == 6
    assert expr.substitute({a: b, b: a}, walk=True).src == (b, a)
    assert expr.src == (a, b) and a.replace(arg=7).val == 7
    with pytest.raises(ValueError):
        expr.replace(src=(a,))


@pytest.mark.parametrize("walk", [False, True])
def test_substitute_enter_calls(walk):
    a, b, c = map(UOp.const, (1, 2, 3))
    call = a.sink().call(a)
    for enter in (False, True):
        result = call.substitute({a: b, b: c}, walk=walk, enter_calls=enter)
        replacement = b if walk else c
        assert result.src[1] == replacement
        assert result.src[0].src == (replacement if enter else a,)
        assert call.src == (a.sink(), a)


# Tinygrad v0.14 UOp.const(0.25, dtype=...), including scalar promotion and operand order.
@pytest.mark.parametrize("name,key,weak_key", [
    ("isfinite", "530af915bc5a75396221cb5200039b2afc770d2b25d5f394d2d8ac22c1ac475b",
     "3b2992bee40d6ef61fe96fce30ae8efb1f8697bb384fd24b4339dc9e5d01a3d5"),
    ("tan", "daf528f095d3ffa07f80ffe81193ab55111e793519160f0fd5590b2c82a7dee7",
     "ba27f3a11f4b06643108f69b5245a194314cab63108ac9448c341e3e76aa6d6c"),
    ("quick_gelu", "04f86e8e20fcc02bd15cdb1e39b4b98927a374496e9e67a975de71ba9db725ff",
     "e6217f719e9d3775c71ef7c1b4ea1f43b6ee26af0401b9c5884f40493324f568"),
    ("swish", "535b6b5d814e6927a571c42af3b97c67b8aede42b2b8639e1b80fdf6a06565a3",
     "14b3308f2d8545f195252fd863372b28cf13a9e58d893a226a3d6b4b8169818a"),
])
def test_unary_graph_keys(name, key, weak_key):
    x = UOp.const(0.25, dtype=dtypes.float32)
    assert getattr(x, name)().key.hex() == key
    assert getattr(UOp.const(0.25), name)().key.hex() == weak_key


def test_variable_and_retained_graph():
    n = UOp.variable('n', 1, 5)
    assert n.arg.vmin_vmax == (1, 5) and n.arg.name == 'n'
    assert n.bind(3).unbind() == (n, 3)
    tensor = Tensor([[1., 2.], [3., 4.]]).realize()
    u = tensor.uop
    out = u.permute(1, 0).reshape(-1).flip(-1).shrink(((0, 3),)).pad(((0, 1),))
    assert out.size() == out.max_shape == (4,)
    assert out.bitcast(dtypes.uint32).dtype == dtypes.uint32
    del tensor, u
    gc.collect()
    collect()
    assert Tensor(out).tolist() == [4., 2., 3., 0.]
    assert Tensor(out.square().add(1)).tolist() == [17., 5., 10., 1.]
    with pytest.raises(ValueError):
        out.reshape(3)
    with pytest.raises(ValueError):
        out.permute(0, 1)


def test_no_cross_context_graphs():
    a = UOp.const(1)
    with create(device='CPU') as rt:
        b = rt.Tensor([2]).uop
        for f in (lambda: a + b, lambda: a.alu(Ops.ADD, b), lambda: a.substitute({a: b}),
                  lambda: (a+a).replace(src=(a, b)), lambda: b[a], lambda: a.group(b),
                  lambda: a.end(b), lambda: a.sink(b), lambda: a.after(b), lambda: a.call(b),
                  lambda: a.sum(b), lambda: a.set(1, end=b)):
            with pytest.raises(ValueError):
                f()
    with pytest.raises(RuntimeError):
        b.toposort()


def test_pinned_kernel_range_and_legacy_context():
    assert UOp.range(4, 0).arg == (0, AxisType.WEAK)
    original = UOp.const(1).ctx
    with create(device='CPU') as rt:
        assert UOp.range(rt._ctx, 4, axis_id=1) == UOp.range(4, 1, ctx=rt._ctx)
        assert UOp.range(rt._ctx, bound=4, axis_id=1) == UOp.range(4, 1, ctx=rt._ctx)
        assert UOp.range(rt._ctx, 4, 1, axis_type=AxisType.LOOP).arg == (1, AxisType.LOOP)
        def add(c, a, b):
            i = UOp.range(c.numel(), 0)
            assert i.ctx == UOp.const(1).ctx == c.ctx
            assert i == UOp.range(c.ctx, c.numel(), 0)
            return c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name='custom_add_4'))

        c = rt.Tensor.empty(4)
        args = rt.Tensor([1., 2., 3., 4.]), rt.Tensor([10., 20., 30., 40.])
        out = c.custom_kernel(*args, fxn=add)[0]
        assert out.tolist() == [11., 22., 33., 44.]
        assert UOp.const(1).ctx == original
