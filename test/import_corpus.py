"""Small valid and malformed seeds; no optional parser packages or temp fixtures."""
import base64
import json
from pathlib import Path
import struct
import sys

root = Path(__file__).parent
destination = Path(sys.argv[1])
for fmt in ('ir', 'bundle', 'gguf', 'safetensors', 'onnx'):
    (destination / fmt).mkdir(parents=True, exist_ok=True)
    (destination / fmt / 'empty').write_bytes(b'')

legacy = (root / 'fixtures/pgir19-main.bin').read_bytes()
(destination / 'ir/pgir19').write_bytes(legacy)
(destination / 'bundle/legacy').write_bytes(b'POLYBNDL' + struct.pack('<IIIII', 1, 0, 1, 1, len(legacy)) + legacy)
for dtype, width in [('F32', 4), ('F64', 8), ('F16', 2), ('BF16', 2), ('I64', 8)]:
    header = json.dumps({'x': {'dtype': dtype, 'shape': [2], 'data_offsets': [0, 2 * width]},
                         '__metadata__': {'key': 'value'}}, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 8)
    (destination / 'safetensors' / dtype).write_bytes(struct.pack('<Q', len(header)) + header + bytes(2 * width))

def string(value):
    return struct.pack('<Q', len(value)) + value

for dtype, width in [(0, 4), (1, 2), (30, 2)]:
    data = b'GGUF' + struct.pack('<IQQ', 3, 1, 1)
    data += string(b'general.architecture') + struct.pack('<I', 8) + string(b'llama')
    data += string(b'w') + struct.pack('<IQIQ', 1, 2, dtype, 0)
    data += bytes(-len(data) % 32) + bytes(2 * width)
    (destination / 'gguf' / str(dtype)).write_bytes(data)

fixture = json.loads((root / 'fixtures/onnx.json').read_text())
for case in fixture['cases']:
    data = base64.b64decode(case['onnx'])
    # Large real-model blobs are unnecessary for byte/shape/ownership fuzzing.
    if len(data) <= 4096 and not case['dimensions'] and not case['external']:
        (destination / 'onnx' / case['name']).write_bytes(data)

# Keep the saved regressions in the mutation corpus as well as the C suite.
for source in sorted((root / 'fixtures/import_fuzz').iterdir()):
    fmt = source.name.split('-', 1)[0]
    if source.is_file() and fmt in ('ir', 'bundle', 'onnx'):
        (destination / fmt / source.name).write_bytes(source.read_bytes())
