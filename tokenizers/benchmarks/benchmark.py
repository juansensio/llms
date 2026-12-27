"""Reproducible El Quijote benchmarks. See README.md for measurement boundaries."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata

import sentencepiece as spm
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe_api import Model, NativeBatch, ROOT, MARKERS

BOOK = ROOT.parent / "data/el_quijote.txt"
DEFAULT_THREADS = sorted(set(n for n in (1, 2, 4, 8, os.cpu_count()) if n <= os.cpu_count()))
# Leave the last space before a letter for the following word. For other
# whitespace runs, match through their end without consuming a word prefix.
PATTERN = (r" ?\p{L}[\p{L}\p{M}]*|\p{N}{1,3}|\p{M}+|"
           r"[^\s\p{L}\p{M}\p{N}]+|\s+(?= \p{L})|\s+")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def corpus(nfc):
    data = BOOK.read_bytes()
    split = data.index(b"\n", 9 * len(data) // 10) + 1
    def rows(b):
        lines = b.decode().removesuffix("\n").split("\n")
        return [unicodedata.normalize("NFC", s) for s in lines] if nfc else lines
    return rows(data[:split]), rows(data[split:])


def sp_train(lines, path, target, workers):
    # Both trainers consume the same UTF-8 records without LF delimiters.
    with path.open("wb") as stream:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(lines), model_writer=stream, model_type="bpe",
            vocab_size=target, num_threads=workers, byte_fallback=True,
            normalization_rule_name="identity", character_coverage=1.0,
            add_dummy_prefix=False, remove_extra_whitespaces=False,
            max_sentence_length=8192, hard_vocab_limit=False, shuffle_input_sentence=False,
            input_sentence_size=0, pad_id=3, minloglevel=2)


def c_train(lines, path, target, workers):
    m = Model.fit(lines, target, workers)
    m.save(path)
    m.close()


def custom_encoding(model):
    specials = {name.decode(): i for i, name in enumerate(MARKERS, 256)}
    ranks = {model.piece(i): i for i in range(len(model)) if not 256 <= i < 256 + len(MARKERS)}
    if len(ranks) + len(specials) != len(model):
        raise ValueError("duplicate token byte strings")
    return tiktoken.Encoding("quijote", pat_str=PATTERN, mergeable_ranks=ranks,
                             special_tokens=specials)


def measure(fn, samples, seconds):
    start = time.perf_counter()
    fn()
    cold = time.perf_counter() - start
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        count = 0
        while True:
            fn()
            count += 1
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                break
        times.append(elapsed / count)
    return cold, times


def chunks(rows, n):
    return [rows[i:i+n] for i in range(0, len(rows), n)]


def run(args):
    rng = random.Random(42)
    results = []
    metadata = dict(platform=platform.platform(), cpu_count=os.cpu_count(),
                    python=sys.version, argv=sys.argv, corpus_sha256=digest(BOOK.read_bytes()),
                    source_sha256=digest((ROOT/"bpe.c").read_bytes()),
                    library_sha256=digest((ROOT/"libbpe.so").read_bytes()),
                    packages={p: importlib.metadata.version(p) for p in ("tiktoken", "sentencepiece")},
                    compiler=subprocess.check_output([os.environ.get("CC", "cc"), "--version"],
                                                     text=True).splitlines()[0],
                    cflags=os.environ.get("CFLAGS", "-O3 -std=c11 -Wall -Wextra -Wpedantic"),
                    settings={k: v for k, v in vars(args).items() if k != "output"},
                    models={})
    args.output.parent.mkdir(exist_ok=True, parents=True)

    def report(name, op, target, actual, workers, batch_size, nbytes, ntokens, timing):
        cold, times = timing
        median = statistics.median(times)
        row = dict(form=form, engine=name, operation=op, target=target, vocab=actual,
                   threads=workers, batch=batch_size, bytes=nbytes, tokens=ntokens,
                   bytes_per_token=nbytes/ntokens if ntokens else None,
                   tokens_per_1000_nfc_chars=1000*ntokens/nchars if ntokens else None,
                   tokens_per_word=ntokens/nwords if ntokens else None,
                   first_ms=1000*cold, median_ms=1000*median,
                   min_ms=1000*min(times), max_ms=1000*max(times),
                   MB_s=nbytes/median/1e6, tokens_s=ntokens/median if ntokens else None,
                   samples_ms=json.dumps([s*1000 for s in times]))
        results.append(row)

    for form in args.forms:
        train, test = corpus(form == "NFC")
        if max(len(s.encode()) for s in train) > 8192:
            raise ValueError("raise SentencePiece's max_sentence_length")
        # SentencePiece ignores empty training lines. Neither learner has
        # cross-record merges, so remove them from both training iterators.
        train = [s for s in train if s]
        ntrain = sum(len(s.encode()) for s in train)
        ntest = sum(len(s.encode()) for s in test)
        nchars = sum(len(unicodedata.normalize("NFC", s)) for s in test)
        nwords = sum(len(s.split()) for s in test)
        print(form, len(train), "training records,", len(test), "test records", flush=True)
        for target in args.vocab:
            with tempfile.TemporaryDirectory() as tmp:
                paths = {k: Path(tmp)/k for k in ("C", "SentencePiece")}
                jobs = [(name, w) for name in paths for w in args.threads]
                rng.shuffle(jobs)
                previous = {}
                for name, w in jobs:
                    fn = c_train if name == "C" else sp_train
                    path = paths[name]
                    timing = measure(lambda: fn(train, path, target, w), args.samples, 0)
                    sha = digest(path.read_bytes())
                    if name == "C":
                        actual = len(Model(path))
                        if name in previous and previous[name] != sha:
                            raise RuntimeError("non-deterministic C training")
                    else:
                        actual = spm.SentencePieceProcessor(model_file=str(path)).vocab_size()
                    previous[name] = sha
                    metadata["models"][f"{form}/{target}/{name}/{w}"] = sha
                    report(name, "train", target, actual, w, 0, ntrain, 0, timing)
                c = Model(paths["C"])
                sp = spm.SentencePieceProcessor(model_file=str(paths["SentencePiece"]))
                models = {"C": c, "C-native": c, "SentencePiece": sp}
                gold = c.convert(test)
                try:
                    custom = custom_encoding(c)
                    if any(custom.encode_ordinary(s) != ids for s, ids in zip(test, gold)):
                        raise ValueError("held-out IDs differ")
                    models["tiktoken-same"] = custom
                except ValueError as exc:
                    print("Skipping matched-rank comparison:", exc)
                if target == args.vocab[0]:
                    for name in ("gpt2", "cl100k_base"):
                        models[name] = tiktoken.get_encoding(name)
                for name, model in models.items():
                    pretrained = name in ("gpt2", "cl100k_base")
                    actual = (len(c) if model is c else sp.vocab_size() if model is sp
                              else model.n_vocab)
                    jobs = [(w, b) for b in args.batch for w in args.threads if b > 1 or w == 1]
                    rng.shuffle(jobs)
                    for w, b in jobs:
                        def call(rows, decode):
                            if model is c:
                                out = c.convert(rows, w, decode)
                                return [s.decode() for s in out] if decode else out
                            if model is sp:
                                return (sp.decode if decode else sp.encode)(rows, num_threads=w)
                            if b == 1:
                                return [(model.decode if decode else model.encode_ordinary)(rows[0])]
                            return (model.decode_batch if decode else model.encode_ordinary_batch)(
                                rows, num_threads=w)
                        texts = chunks(test, b)
                        ids = [call(rows, False) for rows in texts]
                        if [call(rows, True) for rows in ids] != texts:
                            raise RuntimeError(f"lossy round trip: {form} {name} {w} {b}")
                        if name in ("C", "C-native", "tiktoken-same") and [row for group in ids for row in group] != gold:
                            raise RuntimeError(f"ID mismatch: {name} {w} {b}")
                        ntokens = sum(len(row) for group in ids for row in group)
                        for op, batches in [("encode", texts), ("decode", ids)]:
                            decode = op == "decode"
                            if name == "C-native":
                                native = [NativeBatch(c, rows, decode) for rows in batches]
                                def perform():
                                    for job in native:
                                        job.run(w)
                            else:
                                def perform():
                                    for rows in batches:
                                        call(rows, decode)
                            timing = measure(perform, args.samples, args.seconds)
                            if name == "C-native":
                                for job in native:
                                    job.close()
                            report(name, op, 0 if pretrained else target, actual, w, b,
                                   ntest, ntokens, timing)
                    print(form, target, name, "done", flush=True)
    def key(r):
        return tuple(r[k] for k in ("form", "target", "engine", "operation", "batch"))
    baseline = {key(r): r["median_ms"] for r in results if r["threads"] == 1}
    for r in results:
        r["speedup"] = baseline.get(key(r), float("nan")) / r["median_ms"]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda r: (*key(r), r["threads"])))
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print("Saved", args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", nargs="+", type=int, default=DEFAULT_THREADS)
    p.add_argument("--batch", nargs="+", type=int, default=[1, 32, 256])
    p.add_argument("--vocab", nargs="+", type=int, default=[1024, 4096, 8192])
    p.add_argument("--forms", nargs="+", choices=["NFD", "NFC"], default=["NFD", "NFC"])
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--seconds", type=float, default=.02, help="minimum seconds per encode/decode sample")
    p.add_argument("--output", type=Path, default=ROOT/"benchmarks/results/benchmarks.csv")
    args = p.parse_args()
    if min(*args.threads, *args.batch, *args.vocab, args.samples) < 1:
        p.error("all counts must be positive")
    run(args)
