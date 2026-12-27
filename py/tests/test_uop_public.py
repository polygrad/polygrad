"""Public raw graph construction, inspection and ownership."""

import gc

import pytest

from polygrad import Context, Tensor, UOp, collect, create, dtypes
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


@pytest.mark.parametrize("base", [UOp, Tensor])
def test_elementwise_operand_folds(base):
    x = base.const(7)
    assert x.usum() is x
    for result, op, expected in [(x.usum(1, 2), Ops.ADD, 10), (x.uprod([1, 2]), Ops.MUL, 14),
                                 (x.uand(6, 3), Ops.AND, 2)]:
        assert isinstance(result, base)
        t = result if base is Tensor else Tensor(result)
        assert t.uop.op is op and t.uop.src[0].op is op and t.item() == expected
    with pytest.raises(ValueError):
        x.uprod([1], 2)
    scalar, other = UOp.const(1., dtypes.float32), Tensor.const(2)
    assert x.ufix(other) is other
    wrapped = x.ufix(scalar)
    assert isinstance(wrapped, base)
    assert (wrapped.uop if base is Tensor else wrapped) == scalar


@pytest.mark.parametrize("name, expected", [("HALF", dtypes.float16), ("DOUBLE", dtypes.float64)])
@pytest.mark.parametrize("inspect_dtype", [False, True])
def test_log2_after_default_float_context(name, expected, inspect_dtype):
    with Context(DEFAULT_FLOAT=name):
        y = Tensor([1, 2, 8]).log2()
        if inspect_dtype:
            assert y.dtype == expected
    y.realize()
    assert y.dtype == expected
    assert y.tolist() == [0., 1., 3.]


def test_constant_casts():
    assert UOp.const(259).ccast(dtypes.uint8) == UOp.const(3, dtypes.uint8)
    flag = UOp.const(True)
    assert flag.ccast(dtypes.bool) == flag
    forced = UOp.cconst(True, dtypes.bool)
    assert forced.op is Ops.CAST and forced.src == (flag,) and forced.val is True
    x = UOp.const(3) + 1
    assert x.ccast(dtypes.float32) == x.cast(dtypes.float32)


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
        reduced = x.reduce(i, j, arg=op)
        assert reduced == x.reduce(i, j, op=op.name) and reduced.src[1:] == (i, j)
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
    assert UOp.const(257).cast(dtypes.uint8).cast(dtypes.int).ssimplify() == 1
    assert UOp.const(0.3).cast(dtypes.half).cast(dtypes.float).ssimplify() == 0.300048828125
    assert UOp.const(2**64-1, dtype=dtypes.uint64).ssimplify() == 2**64-1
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


# Tinygrad v0.15 UOp.const(0.25, dtype=...), including scalar promotion and operand order.
@pytest.mark.parametrize("name,key,weak_key", [
    ("isfinite", "d5992c2e2ee4252562e351999ef4cc1bf0bea77c0e8bdb1ecad789315d4b800f",
     "00a68829b526d304db9653de288fa54402e029360ee27356b18235104a6ebe1b"),
    ("tan", "edda29301239f268087b92683b4eccb6d97fd54f68278c881d2c2267a6356844",
     "7f42da8df1b37be9e1d8f4ad123feec0ba22e65c5470765a980765242583a08e"),
    ("quick_gelu", "6ba3311e9e5ddef896b7ed540ee4a736d623c40a30d39c16fa9c2bb1bac4c6f4",
     "b4831814113a31dcc2c95ab32e90ff8d2b884846ed658d5b55f6043f1a5a05d8"),
    ("swish", "aa5b2dcbcec13cf8160355de972ee4ce8411a5ab6f15a41a329b118f9d2e3083",
     "29ba2c729bd0d427b7a04ef95ae7be956cb6e0e6e966b26d7deefe1e024b63ed"),
])
def test_unary_graph_keys(name, key, weak_key):
    x = UOp.const(0.25, dtype=dtypes.float32)
    assert getattr(x, name)().key.hex() == key
    assert getattr(UOp.const(0.25), name)().key.hex() == weak_key


@pytest.mark.parametrize("dtype,x,expected", [
    (dtypes.int8, 257, 1), (dtypes.uint64, -1, 2**64-1), (dtypes.uint8, -3.9, 253),
    (dtypes.int32, float("inf"), 2**31-1), (dtypes.int32, float("-inf"), -2**31),
    (dtypes.int32, float("nan"), 0), (dtypes.int64, 1e100, 0),
    (dtypes.float16, 1.00048828125, 1.0), (dtypes.float32, 1/3, 0.3333333432674408),
])
def test_constant_width_is_on_cast(dtype, x, expected):
    value = UOp.const(x, dtype)
    assert value.op == Ops.CAST and value.dtype == dtype
    assert value.val == dtype.const(x) == expected
    assert value.src == (UOp.const(expected),)
    assert Tensor.const(x, dtype).uop == value
    fill = Tensor.full((2, 3), x, dtype=dtype, buffer=False)
    assert fill.uop.op == Ops.EXPAND and fill.uop.src[0] == value
    assert fill.tolist() == [[expected]*3]*2


def test_variables_include_exported_slots_and_deduplicate_bound_values():
    n, b = UOp.variable('n', 1, 8), UOp.variable('b', 1, 8)
    assert n.expr == n.bind(3).expr == 'n'
    assert (n.bind(3)+b+n.bind(5)).variables() == [b, n]
    body, args = (Tensor([1., 2., 3., 4.]).realize()[:n.bind(3)]+1).export()
    var, = body.variables()
    assert var.op == Ops.EXTERN and var.is_variable and not var.is_bound_var
    assert var.expr == f'e{var.arg.slot}' and var.arg.name is None
    assert args[var.arg.slot].unbind() == (n, 3)
    with pytest.raises(AssertionError):
        var.bind(3)


def test_bound_param_owns_value_without_a_store():
    n = UOp.variable('length', -2, 8)
    assert n.op == Ops.PARAM and n.is_variable and not n.is_bound_var
    assert n.arg.val is None and n.unbound() == n
    for value in (0, -2, 5):
        b = n.bind(value)
        assert b.op == Ops.PARAM and b.src == n.src
        assert b.arg.val == value and b.is_variable and b.is_bound_var
        assert b.unbind() == (n, value)
        assert n.bind(UOp.const(value)) == b
        assert b.unbound() == n
        assert (b.vmin, b.vmax) == (-2, 8)
        with pytest.raises(AssertionError):
            b.bind(0)
    with pytest.raises(AssertionError):
        n.bind(9)
    assert n.bind(0).key != n.bind(1).key != n.key


def test_point_ranges_simplify_before_broadcast():
    for lo, hi, size in ((0, 0, 0), (2, 2, 2), (1, 1, 4)):
        x = Tensor.empty(UOp.variable('n', lo, hi))
        assert x.shape == (lo,) and isinstance(x.shape[0], int)
        assert x.expand(size).shape == (size,)
    for lo, hi, size in ((2, 2, 3), (0, 1, 1), (0, 1, 4)):
        with pytest.raises(ValueError):
            Tensor.empty(UOp.variable('n', lo, hi)).expand(size)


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


def test_group_uses_empty_stack_and_keeps_effect_order():
    x = UOp.const(2)
    a, b = x + 1, x + 3
    empty = UOp.group()
    assert empty.op is Ops.STACK and not empty.src and empty.dtype == dtypes.void
    assert UOp.group(None) == empty and a.group() is a
    assert a.group(None).src == (empty, a)
    group = UOp.group(a, None, b)
    assert group.op is Ops.AFTER and group.src == (empty, a, b)
    assert group.dtype == dtypes.void


def test_no_cross_context_graphs():
    a = UOp.const(1)
    with create(device='CPU') as rt:
        b = rt.Tensor([2]).uop
        for f in (lambda: a + b, lambda: a.alu(Ops.ADD, b), lambda: a.substitute({a: b}),
                  lambda: (a+a).replace(src=(a, b)), lambda: b[a], lambda: a.group(b),
                  lambda: a.end(b), lambda: a.sink(b), lambda: a.after(b), lambda: a.call(b),
                  lambda: a.sum(b), lambda: a.set(1, end=b), lambda: rt.Tensor([2]).ufix(a)):
            with pytest.raises(ValueError):
                f()
    with pytest.raises(RuntimeError):
        b.toposort()


def test_pinned_kernel_range_and_legacy_context():
    assert UOp.range(4, 0).arg == (AxisType.LOOP, 0)
    assert UOp.range(4, 0).key.hex() == '2201874061b69062838851897956e2b6c940c22df5e557f3f012a72ea3e833c9'
    assert UOp.range(4, 3, AxisType.WEAK).arg == (AxisType.WEAK, 3)
    original = UOp.const(1).ctx
    with create(device='CPU') as rt:
        assert UOp.range(rt._ctx, 4, axis_id=1) == UOp.range(4, 1, ctx=rt._ctx)
        assert UOp.range(rt._ctx, bound=4, axis_id=1) == UOp.range(4, 1, ctx=rt._ctx)
        assert UOp.range(rt._ctx, 4, 1, axis_type=AxisType.LOOP).arg == (AxisType.LOOP, 1)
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
