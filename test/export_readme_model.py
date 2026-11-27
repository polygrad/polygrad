"""Generate the browser fixture by executing the actual root README producer."""

import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from polygrad import Model


root = Path(__file__).resolve().parents[1]
section = (root / 'README.md').read_text().split('## Quickstart: Models\n', 1)[1]
code = re.search(r'```python\n(.*?)```', section, re.S).group(1)
destination = Path(sys.argv[1]).resolve()
destination.mkdir(parents=True, exist_ok=True)
original = Path.cwd()
with tempfile.TemporaryDirectory(dir=destination) as work:
    os.chdir(work)
    try:
        exec(compile(code, str(root / 'README.md'), 'exec'), {'__name__': '__main__'})
        model = Model.load('linear.pgb')
        try:
            result = model.forward(x=np.array([3, 4, 5, 6, 7], dtype=np.float32))
            np.testing.assert_allclose(result['prediction'], [11, 14, 17, 20, 23], rtol=0, atol=0.1)
        finally:
            model.dispose()
        # A failed producer must not leave a newer fixture that Make can reuse.
        Path('linear.pgb').replace(destination / 'linear.pgb')
    finally:
        os.chdir(original)
