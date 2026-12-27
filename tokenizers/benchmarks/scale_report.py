"""Check the full experiment matrix before publishing results."""
import csv
import json
import platform
import subprocess
from collections import defaultdict
from importlib.metadata import version
from statistics import median

from scale_bench import CACHE, DOMAINS, HEADER, ROOT, TARGETS
from scale_data import digest

APIS = ("native", "python")
ENGINES = ("C", "tiktoken")
OPS = ("encode", "decode")


def collect():
    manifest = json.loads((CACHE / "manifest.json").read_text())
    for name in ["train", "train-large", *DOMAINS]:
        if digest(CACHE / name) != manifest[name]["sha256"]:
            raise ValueError(f"{name} has changed")
    training = [json.loads(line) for line in (CACHE / "train.jsonl").read_text().splitlines()]
    if sorted((r["engine"], r["actual"]) for r in training) != [
            (e, v) for e in ("C", "SentencePiece") for v in TARGETS]:
        raise ValueError("Incomplete training results")
    large = [json.loads(line) for line in (CACHE / "train-large.jsonl").read_text().splitlines()]
    if sorted((r["engine"], r["actual"]) for r in large) != [
            (e, TARGETS[-1]) for e in ("C", "SentencePiece")]:
        raise ValueError("Incomplete 1 GB results")
    training.extend(large)
    timings = defaultdict(dict)
    counts = {}
    raw = []
    for api in APIS:
        for v in TARGETS:
            with (CACHE / f"{api}-{v}.csv").open() as f:
                for row in csv.reader(f):
                    a, vocab, d, engine, op, n, tokens, i, seconds = row
                    key = (a, v, d, engine, op)
                    if (a != api or int(vocab) != v or int(n) != manifest[d]["bytes"]
                            or counts.setdefault((v, d), int(tokens)) != int(tokens)
                            or i in timings[key] or float(seconds) <= 0):
                        raise ValueError(row)
                    timings[key][i] = float(seconds)
                    raw.append(row)
    expected = {(a, v, d, e, op) for a in APIS for v in TARGETS for d in DOMAINS
                for e in ENGINES for op in OPS}
    expected.update(("native", v, d, "no-whole", "encode") for v in TARGETS for d in DOMAINS)
    passes = set(next(iter(timings.values())))
    if timings.keys() != expected or any(set(t) != passes for t in timings.values()):
        raise ValueError("Incomplete inference results")
    with (CACHE / "scan.csv").open() as f:
        scan = list(csv.DictReader(f, fieldnames="domain engine bytes spans pass seconds".split()))
    scan_keys = {(r["domain"], r["engine"], r["pass"]) for r in scan}
    if len(scan) != len(scan_keys) or scan_keys != {
            (d, e, i) for d in DOMAINS for e in ENGINES for i in passes}:
        raise ValueError("Incomplete scan results")
    metadata = dict(platform=platform.platform(), python=platform.python_version(),
                    packages={p: version(p) for p in ("tiktoken", "sentencepiece")},
                    compilers=[subprocess.check_output([p, "--version"], text=True).splitlines()[0]
                               for p in ("cc", "rustc")],
                    inputs=manifest, training=training, scanner=scan)
    (ROOT / "benchmarks/results/scale_results.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (ROOT / "benchmarks/results/scale_results.csv").open("w") as out:
        csv.writer(out, lineterminator="\n").writerows([HEADER, *raw])
    return metadata, {k: median(t.values()) for k, t in timings.items()}, counts


def report(meta, times, tokens):
    lines = ["# Single-thread BPE results", "",
             "Throughput uses decimal MB/s. Each cell uses the median time per document. "
             "Totals divide all bytes by the sum of those medians. "
             "Speedup is tiktoken time divided by C time. "
             "See [methodology](../../README.md#large-corpus-benchmark) for scope and sources.", ""]
    for api in APIS:
        lines += [f"## {api.title()}", "",
                  "| Vocab | Domain | Bytes/token | C encode | tiktoken encode | Speedup | C decode | tiktoken decode | Speedup |",
                  "|---:|:---|---:|---:|---:|---:|---:|---:|---:|"]
        for v in TARGETS:
            for domain in [*DOMAINS, "Total"]:
                ds = DOMAINS if domain == "Total" else [domain]
                mb = sum(meta["inputs"][d]["bytes"] for d in ds) / 1e6
                bpt = mb * 1e6 / sum(tokens[v, d] for d in ds)
                line = f"| {v // 1024}K | {domain} | {bpt:.2f} |"
                for op in OPS:
                    c, tk = [sum(times[api, v, d, e, op] for d in ds) for e in ENGINES]
                    line += f" {mb/c:.1f} | {mb/tk:.1f} | {tk/c:.2f}× |"
                lines.append(line)
        lines.append("")
    lines += ["## Whole-span lookup and splitting", "",
              "Each percentage is the fraction of native encode time saved by enabling lookup. "
              "Negative means lookup took longer. The last two columns time splitting alone, "
              "in milliseconds, independent of vocabulary.", "",
              "| Domain | 32K | 64K | 128K | C scan | tiktoken scan |",
              "|:---|---:|---:|---:|---:|---:|"]
    for domain in [*DOMAINS, "Total"]:
        ds = DOMAINS if domain == "Total" else [domain]
        line = f"| {domain} |"
        for v in TARGETS:
            on, off = [sum(times["native", v, d, e, "encode"] for d in ds)
                       for e in ("C", "no-whole")]
            line += f" {1-on/off:+.1%} |"
        for e in ENGINES:
            t = sum(median(float(r["seconds"]) for r in meta["scanner"]
                           if r["domain"] == d and r["engine"] == e) for d in ds)
            line += f" {1000*t:.1f} |"
        lines.append(line)
    lines += ["", "## Training", "", "One fit and save per process. Memory includes Python and input rows.",
              "", "| Trainer | MB | Vocab | Seconds | Pre-fit peak MiB | Peak MiB |",
              "|:---|---:|---:|---:|---:|---:|"]
    for r in meta["training"]:
        lines.append(f'| {r["engine"]} | {r["bytes"]/1e6:.1f} | {r["actual"]} | {r["seconds"]:.2f} | '
                     f'{r["pre_fit_peak_MiB"]:.0f} | {r["peak_MiB"]:.0f} |')
    (ROOT / "benchmarks/results/scale_results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(*collect())
