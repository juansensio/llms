"""One worker, one document per domain. Verify outputs before measuring."""
import argparse
import csv
import shutil
import subprocess
import tarfile
import time

from benchmark import PATTERN, custom_encoding
from bpe_api import ROOT, Model
from scale_data import CACHE, RAW, DOMAINS, digest
from scale_train import TARGETS

CRATE = RAW / "tiktoken-0.14.0"
HEADER = "api,vocab,domain,engine,op,bytes,tokens,pass,seconds".split(",")


def build():
    archive = RAW / "tiktoken.tar.gz"
    if digest(archive) != "1aa4b5bfacafe8f18133a56770fef19690ebc255469e48296d8010d23fcf041d":
        raise ValueError("unexpected upstream tiktoken archive")
    with tarfile.open(archive) as tar:
        tar.extractall(RAW, filter="data")
    (CRATE / "examples").mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "benchmarks/scale_native.rs", CRATE / "examples/scale.rs")
    shutil.copyfile(ROOT / "benchmarks/scale_Cargo.lock", CRATE / "Cargo.lock")
    obj = CACHE / "bench.o"
    subprocess.run(["cc", "-O3", "-std=c11", "-c", ROOT / "benchmarks/scale_native.c", "-o", obj], check=True)
    subprocess.run(["cargo", "rustc", "--locked", "--release", "--example", "scale",
                    "--", "-C", f"link-arg={obj}"], cwd=CRATE, check=True)


def python_case(model, tik, domain, samples, writer):
    data = (CACHE / domain).read_bytes()
    text = data.decode()
    ids = tik.encode_ordinary(text)
    cases = [
        ("C", "encode", lambda: model.convert([text])[0]),
        ("tiktoken", "encode", lambda: tik.encode_ordinary(text)),
        ("C", "decode", lambda: model.convert([ids], decode=True)[0].decode()),
        ("tiktoken", "decode", lambda: tik.decode(ids, errors="strict")),
    ]
    for engine, op, call in cases:
        if call() != (ids if op == "encode" else text):
            raise ValueError((engine, op, domain, len(model)))
    for i in range(samples):
        for engine, op, call in cases[i % 4:] + cases[:i % 4]:
            start = time.perf_counter()
            call()
            elapsed = time.perf_counter() - start
            writer.writerow(["python", len(model), domain, engine, op, len(data), len(ids), i, elapsed])


def run(api, samples):
    if api == "native":
        build()
        with (CACHE / "scan.csv").open("w") as out:
            subprocess.run([CRATE / "target/release/examples/scale", CACHE / "C-32768",
                            str(samples), PATTERN, "scan", *DOMAINS], cwd=CACHE, stdout=out, check=True)
    for target in TARGETS:
        path = CACHE / f"C-{target}"
        with (CACHE / f"{api}-{target}.csv").open("w", buffering=1) as out:
            if api == "native":
                subprocess.run([CRATE / "target/release/examples/scale", path, str(samples),
                                PATTERN, "full", *DOMAINS], cwd=CACHE, stdout=out, check=True)
            else:
                model = Model(path)
                tik = custom_encoding(model)
                for domain in DOMAINS:
                    python_case(model, tik, domain, samples, csv.writer(out, lineterminator="\n"))
                    print(api, target, domain, flush=True)
                model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", choices=("native", "python", "both"), default="both")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    for api in ("native", "python") if args.api == "both" else (args.api,):
        run(api, args.samples)
