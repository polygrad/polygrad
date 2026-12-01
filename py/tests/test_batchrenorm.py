"""CrossQ normalization values and state from pinned SB3-Contrib a8af6368."""
import json
from pathlib import Path

import numpy as np
import pytest

from polygrad import Runtime


FIXTURE = json.loads((Path(__file__).resolve().parents[2] / 'test/fixtures/batchrenorm.json').read_text())


def test_batchrenorm_reference_and_admission():
    with Runtime(device='CPU') as rt:
        layer = rt.nn.BatchRenorm(2, eps=.125, momentum=.25, warmup_steps=1)
        tensor = lambda a: rt.Tensor(np.asarray(a, np.float32))
        layer.scale.assign(tensor([1.5, -.5])).realize()
        layer.bias.assign(tensor([.25, .75])).realize()
        for row in FIXTURE['cases']:
            x = tensor(row['x'])
            y, stats = layer.prepare(x)
            grads = (y * tensor(FIXTURE['weights'])).sum().gradient(x, layer.scale, layer.bias)
            y.realize(stats, *grads)
            np.testing.assert_allclose(y.numpy(), row['y'], atol=3e-5)
            for g, k in zip(grads, ('dx', 'dscale', 'dbias')):
                np.testing.assert_allclose(g.numpy(), row[k], atol=3e-5)
            if row['admit']:
                layer.commit(stats)
            np.testing.assert_allclose(layer.ra_mean.numpy(), row['mean'], atol=2e-6)
            np.testing.assert_allclose(layer.ra_var.numpy(), row['var'], rtol=2e-6)
            assert layer.steps.item() == row['steps']
        np.testing.assert_allclose(layer(tensor(FIXTURE['eval_input'])).numpy(), FIXTURE['eval_output'], atol=3e-5)
        assert layer.steps.item() == 3
        assert set(rt.nn.get_state_dict(layer)) == {'scale', 'bias', 'ra_mean', 'ra_var', 'steps'}


def test_batchrenorm_jit_tracks_accepted_phases_and_restores_state():
    with Runtime(device='CPU') as rt:
        layer = rt.nn.BatchRenorm(2, eps=.125, momentum=.25, warmup_steps=1)
        tensor = lambda a: rt.Tensor(np.asarray(a, np.float32)).realize()
        layer.scale.assign(tensor([1.5, -.5])).realize()
        layer.bias.assign(tensor([.25, .75])).realize()
        layer.steps.realize(layer.ra_mean, layer.ra_var)
        forward = rt.jit(layer.prepare)
        commit = rt.jit(layer.commit)
        for row in FIXTURE['cases']:
            y, stats = forward(tensor(row['x']))
            np.testing.assert_allclose(y.numpy(), row['y'], atol=3e-5)
            if row['admit']:
                commit(stats)
            assert layer.steps.item() == row['steps']
            np.testing.assert_allclose(layer.ra_mean.numpy(), row['mean'], atol=3e-5)
            np.testing.assert_allclose(layer.ra_var.numpy(), row['var'], rtol=2e-6)
        replacement = rt.nn.BatchRenorm(2, eps=.125, momentum=.25, warmup_steps=1)
        rt.nn.load_state_dict(replacement, rt.nn.get_state_dict(layer), verbose=False)
        np.testing.assert_allclose(replacement(tensor(FIXTURE['eval_input'])).numpy(), FIXTURE['eval_output'], atol=3e-5)
        assert replacement.steps.item() == 3


def test_batchrenorm_rejected_inputs_do_not_mutate_state():
    with Runtime(device='CPU') as rt, Runtime(device='CPU') as other:
        layer = rt.nn.BatchRenorm(2, affine=False)
        assert set(rt.nn.get_state_dict(layer)) == {'ra_mean', 'ra_var', 'steps'}
        for bad in (rt.Tensor.zeros(1, 2), rt.Tensor.zeros(3, 1), rt.Tensor.zeros(2, 2, dtype='int32'),
                    other.Tensor.zeros(3, 2)):
            with pytest.raises(ValueError):
                layer.prepare(bad)
        for bad in (rt.Tensor.zeros(1, 2), rt.Tensor.zeros(2, 3), other.Tensor.zeros(2, 2)):
            with pytest.raises(ValueError):
                layer.commit(bad)
        assert layer.steps.item() == 0
        np.testing.assert_array_equal(layer.ra_mean.numpy(), [0., 0.])
        np.testing.assert_array_equal(layer.ra_var.numpy(), [1., 1.])


def test_batchrenorm_first_admission_after_jit_capture():
    with Runtime(device='CPU') as rt:
        layer = rt.nn.BatchRenorm(2, eps=.125, momentum=.25, affine=False, warmup_steps=0)
        compiled = rt.jit(layer.prepare)
        def x():
            return rt.Tensor([[10., 20.], [30., 60.]], dtype='float32').realize()
        # First two batches rejected. The first accepted update follows capture.
        compiled(x())
        compiled(x())
        _, moments = compiled(x())
        layer.commit(moments)
        got, _ = compiled(x())
        expected, _ = layer.prepare(x())
        np.testing.assert_allclose(got.numpy(), expected.numpy(), atol=3e-5)
        assert layer.steps.item() == 1


def test_batchrenorm_bundle_restores_admitted_state(tmp_path):
    with Runtime(device='CPU', logical='always') as rt:
        layer = rt.nn.BatchRenorm(2, eps=.125, momentum=.25, warmup_steps=1)
        tensor = lambda a: rt.Tensor(np.asarray(a, np.float32))
        layer.scale.assign(tensor([1.5, -.5])).realize()
        layer.bias.assign(tensor([.25, .75])).realize()
        for row in FIXTURE['cases']:
            if row['admit']:
                y, stats = layer.prepare(tensor(row['x']))
                y.realize(stats)
                layer.commit(stats)
        before_save = {name: t.numpy().copy() for name, t in rt.nn.get_state_dict(layer).items()}
        model = rt.Model.from_callable(layer, inputs={'x': rt.Tensor.empty(1, 2)})
        try:
            path = tmp_path / 'normalizer.pgb'
            path.write_bytes(model.save_bundle(include_optimizer=False))
        finally:
            model.free()

    with Runtime(device='CPU') as rt:
        restored = rt.Model.from_bundle(path.read_bytes())
        try:
            trainable = {r['name'] for r in restored.bindings() if r['trainable']}
            assert trainable == {'scale', 'bias'}
            assert int(restored.read_buffer('steps').item()) == 3
            for name, value in before_save.items():
                np.testing.assert_array_equal(restored.read_buffer(name).reshape(value.shape), value)
            for _ in range(2):
                out = restored.forward(x=np.asarray(FIXTURE['eval_input'], np.float32))
                np.testing.assert_allclose(out['output'], FIXTURE['eval_output'], atol=3e-5)
            assert int(restored.read_buffer('steps').item()) == 3
        finally:
            restored.free()
