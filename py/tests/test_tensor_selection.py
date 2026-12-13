"""Selection and sampling cases shared with pinned Tinygrad."""

import pytest

from polygrad import JitError, Tensor, TinyJit, dtypes


def test_masked_select_and_nonzero():
    x = Tensor([[1., 0., 3.], [4., 5., 0.]])
    mask = Tensor([True, False, True])
    for n in (None, 0, 1, 6):
        end = 4 if n is None else n
        y = x.masked_select(mask, size=n, fill_value=-1)
        assert y.tolist() == [1., 3., 4., 0., -1., -1.][:end]
        z = x.nonzero(size=n, fill_value=-1)
        assert z.dtype == dtypes.int32 and z.shape == (end, 2)
        assert z.tolist() == [[0, 0], [0, 2], [1, 0], [1, 1], [-1, -1], [-1, -1]][:end]
        assert Tensor(1).nonzero(size=n).shape == (1 if n is None else n, 0)
    assert Tensor(0).nonzero().shape == (0, 0)
    assert Tensor([]).nonzero().shape == (0, 1)
    assert Tensor([]).nonzero(size=2, fill_value=-1).tolist() == [[-1], [-1]]
    assert Tensor([0, 0]).nonzero().shape == (0, 1)
    with pytest.raises(RuntimeError):
        x.masked_select(x)


def test_masked_select_gradient():
    x = Tensor([1., 2., 3.])
    y = x.masked_select(Tensor([False, True, True]), size=4)
    assert y.sum().gradient(x)[0].tolist() == [0., 1., 1.]


def test_masked_select_jit():
    @TinyJit
    def choose(x, m):
        return x.masked_select(m, size=2, fill_value=-1).realize()

    for m, result in (([True, False], [1, -1]), ([True, True], [1, 2]),
                      ([False, True], [2, -1]), ([False, False], [-1, -1])):
        assert choose(Tensor([1, 2]), Tensor(m)).tolist() == result

    dynamic = TinyJit(lambda x: x.nonzero().realize())
    dynamic(Tensor([0, 1]))
    with pytest.raises(JitError):
        dynamic(Tensor([1, 1]))


@pytest.mark.parametrize('replace, expected', [(True, [[2, 2], [1, 1]]), (False, [[2, 0], [1, 2]])])
def test_multinomial(replace, expected):
    Tensor.manual_seed(42)
    x = Tensor([[1., 0., 3.], [0., 5., 1.]])
    y = x.multinomial(2, replacement=replace)
    assert y.dtype == dtypes.int32
    assert y.tolist() == expected
    assert Tensor([0, 1]).multinomial().tolist() == [1]
    with pytest.raises(AssertionError):
        x.multinomial(4)


def test_multinomial_jit_replays_rng():
    Tensor.manual_seed(7)
    weights = Tensor([0.1, 0.2, 0.3, 0.4]).realize()
    sample = TinyJit(lambda: weights.multinomial(3).realize())
    draws = [tuple(sample().tolist()) for _ in range(12)]
    assert all(len(set(draw)) == 3 for draw in draws)
    assert len(set(draws[2:])) > 1
