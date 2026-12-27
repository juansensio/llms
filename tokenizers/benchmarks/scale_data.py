"""Prepare disjoint training and evaluation inputs for scale_bench.py."""
import argparse
import bz2
import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".scale"
RAW = CACHE / "raw"
EU = "es en fr de pl".split()
MULTI = "fra deu rus jpn ara cmn".split()
SOURCES = {
    **{f"{lang}.large.gz": f"https://object.pouta.csc.fi/OPUS-Europarl/v8/mono/{lang}.txt.gz"
       for lang in EU},
    **{f"{lang}.bz2": f"https://downloads.tatoeba.org/exports/per_language/{lang}/{lang}_sentences.tsv.bz2"
       for lang in ["spa", "eng", *MULTI]},
    "python.tar.gz": "https://codeload.github.com/python/cpython/tar.gz/refs/tags/v3.12.8",
    "cities.json": "https://raw.githubusercontent.com/lutangar/cities.json/master/cities.json",
    "tiktoken.tar.gz": "https://codeload.github.com/openai/tiktoken/tar.gz/refs/tags/0.14.0",
}
DOMAINS = ["Spanish", "English", "Multilingual", "Source", "JSON"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dest = RAW / name
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            opts = []
            if name.endswith(".large.gz"):
                opts = ["-r", "0-79999999"]
            subprocess.run(["curl", "-fsSL", "--retry", "2", *opts, url, "-o", tmp], check=True)
            tmp.replace(dest)


def large_training():
    # Polish Europarl is shorter than the other four language editions.
    with (CACHE / "train-large").open("wb") as out:
        for lang in EU:
            remaining = 90_000_000 if lang == "pl" else 227_500_000
            with gzip.open(RAW / f"{lang}.large.gz") as f:
                for line in f:
                    if not line.strip() or len(line) > 8192:
                        continue
                    out.write(line)
                    remaining -= len(line.rstrip(b"\n"))
                    if remaining <= 0:
                        break
                else:
                    raise ValueError(f"short input for {lang}")


def prepare():
    seen = set()
    with (CACHE / "train").open("wb") as out:
        for lang in EU:
            # Partial gzip streams. Stop at a complete record well before the cutoff.
            start = out.tell()
            with gzip.open(RAW / f"{lang}.large.gz") as f:
                for line in f:
                    if not line.strip() or len(line) > 8192:
                        continue
                    seen.add(line.strip())
                    out.write(line)
                    if out.tell() - start >= 40_000_000:
                        break
                else:
                    raise ValueError(lang)

    def sentences(domain, langs, limit):
        with (CACHE / domain).open("wb") as out:
            for lang in langs:
                start = out.tell()
                with bz2.open(RAW / f"{lang}.bz2") as f:
                    for line in f:
                        sentence = line.split(b"\t", 2)[2].strip()
                        if sentence and sentence not in seen:
                            out.write(sentence + b"\n")
                            if out.tell() - start >= limit:
                                break
                print(lang, out.tell() - start, flush=True)

    for domain, languages, limit in zip(DOMAINS[:3], [["spa"], ["eng"], MULTI],
                                        [18_000_000, 26_000_000, 5_000_000]):
        sentences(domain, languages, limit)
    with tarfile.open(RAW / "python.tar.gz") as tar, (CACHE / "Source").open("wb") as out:
        for member in tar:
            if member.isfile() and member.name.endswith((".py", ".h", ".c")):
                data = tar.extractfile(member).read()
                try:
                    data.decode()
                except UnicodeDecodeError:
                    continue
                out.write(data + b"\n")
                if out.tell() >= 26_000_000:
                    break
    cities = (RAW / "cities.json").read_bytes()
    json.loads(cities)
    (CACHE / "JSON").write_bytes(cities)
    large_training()
    manifest_files()


def manifest_files():
    files = [CACHE / name for name in ["train", "train-large", *DOMAINS]]
    manifest = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p), url=SOURCES.get(p.name))
                for p in [*files, *(RAW / name for name in SOURCES)]}
    print("test bytes", sum(p.stat().st_size for p in files[2:]))
    (CACHE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download:
        fetch()
    prepare()
