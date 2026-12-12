"""Fit a two-unit ReLU network and save its predictions on unseen inputs."""

import json
from pathlib import Path
import sys

import numpy as np

from polygrad import Model, Tensor, nn


class Regressor:
    def __init__(self):
        self.hidden = nn.Linear(1, 2)
        self.output = nn.Linear(2, 1)
        # Start with one active unit on each side of the origin.
        self.hidden.weight = Tensor([[1.0], [-1.0]])
        self.hidden.bias = Tensor([0.0, 0.0])
        self.output.weight = Tensor([[0.5, 0.5]])
        self.output.bias = Tensor([0.0])

    def __call__(self, x):
        return {"prediction": self.output(self.hidden(x).relu())}


def train(directory):
    x = np.arange(-2, 2.5, 0.5, dtype=np.float32).reshape(-1, 1)
    held_out = x + 0.25
    model = Model(Regressor(), inputs={"x": Tensor.empty(x.shape)}, targets={"y": Tensor.empty(x.shape)},
                  loss=lambda output, y: (output["prediction"] - y).square().mean())
    try:
        losses = model.fit({"x": x, "y": np.abs(x)}, epochs=200, optimizer="sgd", lr=0.1)
        prediction = model.forward(x=held_out)["prediction"].reshape(-1)
        np.testing.assert_allclose(prediction, np.abs(held_out).reshape(-1), atol=0.02, rtol=0)
        model.save(directory / "relu.pgb", include_optimizer=False)
        reference = {"x": held_out.reshape(-1).tolist(), "prediction": prediction.tolist()}
        (directory / "relu.json").write_text(json.dumps(reference, allow_nan=False))
        print(f"MSE {losses[0]:.6g} -> {losses[-1]:.6g}")
    finally:
        model.dispose()


if __name__ == "__main__":
    train(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
