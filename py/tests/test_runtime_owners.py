"""Simultaneous teardown and registration on independently owned contexts."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
import weakref

import pytest

from polygrad import Runtime
from polygrad import tensor as tensor_module
from polygrad.uop.ops import KernelInfo, UOp


def make_owner(rt, kind, on_release=None):
    x = rt.Tensor([1., 2.]).realize()
    if kind == 'jit':
        fn = rt.jit(lambda v: v + 1)
        fn(x)
        fn(x)
        return fn
    if kind == 'model':
        return rt.Model.from_tensors(inputs={'x': x}, outputs={'y': x + 1})

    def kernel(v):
        v = v.flatten()
        i = UOp.range(v.ctx, v.numel(), 0)
        return v[i].store(v[i]).end(i).sink(arg=KernelInfo(name='identity'))

    class Gradient:
        def __call__(self, grad, call):
            return (None,)

        def __del__(self):
            if on_release:
                on_release()

    return x.custom_kernel(fxn=kernel, grad_fxn=Gradient())[0]


@pytest.mark.parametrize('kind', ['jit', 'model', 'gradient'])
def test_registration_during_peer_teardown(monkeypatch, kind):
    entered, finish = Event(), Event()
    owner_thread = None

    def pause():
        if get_ident() == owner_thread and not entered.is_set():
            entered.set()
            assert finish.wait(15)

    # Pause a live iterator after it has consumed one entry. A register in a
    # different context must leave that iterator valid. Gradient teardown may
    # detach its entire context table directly, without opening an iterator.
    original_iter = weakref.WeakSet.__iter__
    def paused_iter(owners):
        for owner in original_iter(owners):
            pause()
            yield owner
    if kind != 'gradient':
        monkeypatch.setattr(weakref.WeakSet, '__iter__', paused_iter)
    else:
        class CallbackTables(dict):
            def __iter__(self):
                for key in super().__iter__():
                    pause()
                    yield key
        monkeypatch.setattr(tensor_module, '_custom_kernel_grad_fxns',
                            CallbackTables(tensor_module._custom_kernel_grad_fxns))

    def dispose():
        nonlocal owner_thread
        rt = Runtime(device='CPU', logical='always')
        owner = make_owner(rt, kind, pause)
        owner_thread = get_ident()
        try:
            rt.dispose()
            assert owner is not None
        finally:
            entered.set()
            rt.dispose()

    with Runtime(device='CPU', logical='always') as peer, ThreadPoolExecutor(1) as pool:
        closing = pool.submit(dispose)
        try:
            assert entered.wait(15)
            new_owner = make_owner(peer, kind)
        finally:
            finish.set()
        closing.result(timeout=15)
        assert new_owner is not None
        assert peer.Tensor([8]).item() == 8


@pytest.mark.parametrize('kind, method', [('jit', 'reset'), ('model', 'free')])
def test_owner_teardown_can_retry_after_interruption(monkeypatch, kind, method):
    rt = Runtime(device='CPU', logical='always')
    try:
        owner = make_owner(rt, kind)
        with monkeypatch.context() as patch:
            def interrupt():
                raise RuntimeError('interrupted release')
            patch.setattr(owner, method, interrupt)
            with pytest.raises(RuntimeError, match='interrupted release'):
                rt.dispose()
        rt.dispose()
        assert owner._ctx is None
    finally:
        rt.dispose()
