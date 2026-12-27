"""Measure fit + serialization in one fresh process per model."""
import json
import resource
import subprocess
import sys
import time

import sentencepiece as spm

from benchmark import c_train, sp_train
from bpe_api import Model
from scale_data import CACHE

TARGETS = (32768, 65536, 131072)


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024)


def train(engine, target, suffix):
    with (CACHE / f"train{suffix}").open(encoding="utf8") as f:
        rows = [s.rstrip("\n") for s in f]
    n = sum(len(s.encode()) for s in rows)
    path = CACHE / f"{engine}-{target}{suffix}"
    before = peak_mib()
    start = time.perf_counter()
    (c_train if engine == "C" else sp_train)(rows, path, target, 1)
    elapsed = time.perf_counter() - start
    peak = peak_mib()
    actual = len(Model(path)) if engine == "C" else spm.SentencePieceProcessor(
        model_file=str(path)).vocab_size()
    print(json.dumps(dict(engine=engine, target=target, actual=actual, bytes=n,
                          seconds=elapsed, pre_fit_peak_MiB=before, peak_MiB=peak,
                          model_bytes=path.stat().st_size)))


def run_training(suffix):
    with (CACHE / f"train{suffix}.jsonl").open("w") as out:
        for engine in ("C", "SentencePiece"):
            for target in (TARGETS[-1:] if suffix else TARGETS):
                line = subprocess.check_output([sys.executable, __file__, engine, str(target), suffix],
                                               text=True)
                print(line, end="", flush=True)
                out.write(line)
                out.flush()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        train(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    else:
        run_training("")
        run_training("-large")
