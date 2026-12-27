"""Independent differential tests. Run with make test in tokenizers/."""
import collections
import hashlib
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

import regex

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe_api import Model, Policy, ROOT

CLI = os.environ.get("BPE_CLI", str(ROOT / "bpe"))
BOOK = ROOT.parent / "data/el_quijote.txt"
PATTERN = (r" ?\p{L}[\p{L}\p{M}]*|\p{N}{1,3}|\p{M}+|"
           r"[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+")


def split(text):
    # A trailing ASCII space attaches only to a following letter.
    parts = regex.findall(PATTERN, text)
    spans = []
    for p in parts:
        if p.isspace() and spans and spans[-1].isspace():
            spans[-1] += p
        else:
            spans.append(p)
    return [list(s.encode()) for s in spans]


def merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if tuple(ids[i:i+2]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def reference(spans, count):
    rules = []
    for idx in range(256, 256 + count):
        pairs = collections.Counter(pair for row in spans for pair in zip(row, row[1:]))
        if not pairs:
            break
        pair = max(pairs, key=pairs.get)
        rules.append(pair)
        spans = [merge(row, pair, idx) for row in spans]
    return rules, spans


def cli(*args, data=b"", ok=True):
    p = subprocess.run([CLI, *map(str, args)], input=data, capture_output=True)
    if p.returncode != (0 if ok else 1) or b"Sanitizer" in p.stderr or b"runtime error" in p.stderr:
        raise AssertionError((p.returncode, p.stderr))
    return p.stdout


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "model"

    def test_notebook(self):
        cli("train", self.path, "--raw", "--vocab", 306, "--no-specials",
            "--min-freq", 1, BOOK)
        ids = cli("encode", self.path, BOOK)
        self.assertEqual(len(ids), 643168 * 4)
        self.assertEqual(hashlib.sha256(ids).hexdigest(),
                         "581bd136ff95af6399918a60609f4b67c9e86237c905d9489512945dd784676f")
        self.assertEqual(cli("decode", self.path, data=ids), BOOK.read_bytes())

    def test_random(self):
        rng = random.Random(974)
        for i in range(100):
            rows = [rng.randbytes(0) if i == 0 else bytes(rng.choices(range(4), k=rng.randrange(90)))
                    for _ in range(rng.randrange(1, 6))]
            rows += rows[:2]
            rules, expected = reference(list(map(list, rows)), 25)
            m = Model.fit(rows, 281, workers=2, markers=(), minimum=1, spanish=False)
            m.save(self.path)
            actual = [tuple(map(int, line.split()[1:])) for line in
                      cli("inspect", self.path, "--merges").splitlines()[1:]]
            self.assertEqual(actual, rules)
            test = [bytes(rng.choices(range(4), k=n)) for n in (1, 48, 49, 357)]
            extra = list(map(list, test))
            for idx, pair in enumerate(rules, 256):
                extra = [merge(row, pair, idx) for row in extra]
            self.assertEqual(m.convert(rows + test, 3), expected + extra)

    def test_spanish(self):
        rows = ["¿Qué tal? ¡pingüino! año año   dámelo", "  \t\t  ABC   1234567\r\n",
                "€9.00  👋🏾 ⚡ 中文 αβγ की 1234 १२३४", "A\0B", "a" * 123, "a" * 123]
        parts = [span for s in rows for span in split(s)]
        rules, result = reference(parts, 256)
        model = Model.fit(rows, 512, minimum=1, markers=())
        self.assertEqual(len(model), len(rules) + 256)
        self.assertEqual(sum(model.convert(rows), []), sum(result, []))
        self.assertEqual(model.convert(model.convert(rows), decode=True), [s.encode() for s in rows])

    def test_special(self):
        m = Model.fit([b"<X><X>!"], 300, markers=(b"<X>", b"<X>!"), minimum=1,
                      policy=Policy(3, 0))
        self.assertEqual(len(m), 258)
        text = [b"<X><X>!"]
        self.assertEqual(m.convert(text), [list(text[0])])
        self.assertEqual(m.convert(text, policy=Policy(3, 1)), [[256, 257]])
        self.assertEqual(m.convert(text, policy=Policy(1, 0)), [[256, *b"<X>!"]])
        self.assertRaises(ValueError, m.convert, text, policy=Policy(1, 1))
        self.assertRaises(ValueError, m.convert, [[258]], decode=True)
        self.assertEqual(m.convert([[256, 257]], decode=True), text)
        self.assertEqual(m.convert([[256, 65, 257]], decode=True, skip=True), [b"A"])
        for markers in [(b"",), (b"x", b"x")]:
            self.assertRaises(ValueError, Model.fit, [], 300, markers=markers)

    def test_binary(self):
        data = [bytes(range(256)), b"", b"\xf0\x80\x80\x80\xed\xa0\x80\xff", b"a"*10001]
        for mode in [True, False]:
            model = Model.fit(data, 500, spanish=mode)
            self.assertEqual(model.convert(model.convert(data), decode=True), data)
        cli("train", self.path, "--lines", "--threads", 3, data=b"\n".join(data))
        for row in data:
            ids = cli("encode", self.path, "--text", data=row)
            self.assertEqual(cli("decode", self.path, "--text", data=ids), row)
        cli("decode", self.path, data=b"abc", ok=False)
        cli("decode", self.path, "--text", data=b"4294967296", ok=False)
        cli("encode", self.path, "--strict", data=b"<|eos|>", ok=False)
        self.assertEqual(cli("encode", self.path, "--text", "--allow", 257, data=b"<|eos|>"), b"257\n")

    def test_threads(self):
        rows = BOOK.read_bytes().split(b"\n")
        models = []
        for n in (1, 2, 4, 8):
            m = Model.fit(rows, 4096, workers=n)
            m.save(self.path)
            models.append(self.path.read_bytes())
            saved = Model(self.path)
            ids = saved.convert(rows, n)
            self.assertEqual(ids, m.convert(rows))
            self.assertEqual(saved.convert(ids, n, decode=True), rows)
        self.assertEqual(len(set(models)), 1)

    def test_corruption(self):
        cli("train", self.path, data=b"banana banana")
        b = self.path.read_bytes()
        for bad in (b"", b[:12], b[:-1], b+b"x", b[:-5]+b"\xff"*5, b"junk"+b[4:]):
            self.path.write_bytes(bad)
            cli("inspect", self.path, ok=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
