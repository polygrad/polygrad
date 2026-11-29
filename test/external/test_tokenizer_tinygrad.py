"""GGUF vocabulary-ranked BPE versus the pinned Tinygrad implementation."""
import ctypes as C
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIN = (ROOT / 'references/tinygrad_latest').resolve(strict=True)
sys.path.insert(0, str(PIN))
sys.path.insert(0, str(ROOT / 'py/tests'))
from tinygrad.llm import cli
from test_tokenizer import tokenizer_lib


def text_cases():
    return json.loads((ROOT / 'test/fixtures/tokenizer_text_cases.json').read_bytes())


def test_shared_tokenizer_text_cases_match_pin():
    fixtures = ROOT / 'test/fixtures'
    commit = json.loads((fixtures / 'release_scope.json').read_bytes())['reference_commit']
    source = Path(cli.__file__).resolve()
    assert source == PIN / 'tinygrad/llm/cli.py'
    assert source.read_bytes() == subprocess.check_output(
        ['git', '-C', PIN, 'show', f'{commit}:tinygrad/llm/cli.py'])
    config = json.loads((fixtures / 'tokenizer_byte_bpe.json').read_bytes())
    special = {t['content']: t['id'] for t in config['added_tokens']}
    normal = {t: i for t, i in config['model']['vocab'].items() if t not in special}
    reference = cli.SimpleTokenizer(normal, special)
    for case in text_cases():
        assert reference.encode(case['text']) == case['ids']
        assert reference.decode(case['ids']) == case['text']


def test_gguf_vocabulary_matches_tinygrad():
    # Merge candidates crossing character-class boundaries make a wrong split
    # observable; byte-only vocabularies would hide splitter regressions.
    fragments = ["hello", " world", "123456", "...\n\n", "é", "e\u0301",
                 "你好", "١٢٣٤", "\u00a0x", "😀!", "'S", "'ſ", "\r\n", "  x", "\u2003x"]
    texts = ["", "hello world", "hello...\n\nworld", "<end>hello<end>"] + fragments
    rng = random.Random(42)
    for _ in range(1000):
        extra = chr(rng.choice([0x3b1, 0x323af, 0x11f02, 0x1e4d0, 0x85, 0x2028]))
        texts.append(''.join(rng.choices(fragments, k=8)) + extra)
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    encoder = {b: chr(b) for b in bs}
    encoder.update({b: chr(256+i) for i, b in enumerate(b for b in range(256) if b not in bs)})
    raw_vocab = {bytes([b]): b for b in range(256)}
    for text in texts[:19]:
        raw = text.encode()
        for size in range(2, 9):
            for i in range(len(raw) - size + 1):
                raw_vocab.setdefault(raw[i:i+size], len(raw_vocab))
    texts.extend(case['text'] for case in text_cases())
    normal = {''.join(encoder[b] for b in raw): idx for raw, idx in raw_vocab.items()}
    special_id = len(normal)
    reference = cli.SimpleTokenizer(normal, {'<end>': special_id})
    words = list(normal) + ['<end>']
    lib = tokenizer_lib()
    tokens = (C.c_char_p * len(words))(*(word.encode() for word in words))
    types = (C.c_int * len(words))(*([1] * len(normal) + [3]))
    tok = lib.poly_tokenizer_create(tokens, types, len(words))
    assert tok
    try:
        for text in texts:
            expected = reference.encode(text)
            raw = text.encode()
            count = lib.poly_tokenize_utf8(tok, raw, len(raw), None, 2**31 - 1)
            assert count == len(expected), repr(text)
            ids = (C.c_int * count)()
            assert lib.poly_tokenize_utf8(tok, raw, len(raw), ids, count) == count
            assert list(ids) == expected, repr(text)
            size = lib.poly_detokenize(tok, ids, count, None, 0)
            out = C.create_string_buffer(size + 1)
            assert lib.poly_detokenize(tok, ids, count, out, size + 1) == size
            assert out.raw[:size].decode() == reference.decode(expected)
    finally:
        lib.poly_tokenizer_free(tok)
