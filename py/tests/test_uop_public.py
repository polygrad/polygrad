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
