# Tokenizers

**Start here:** [How BPE works and how to explain the benchmarks](docs/EXPLAINED.md).
Walk through a three-word model, follow the C implementation and reproduce the speedup calculations.

## Folder guide

| Location | Contents |
|---|---|
| [tokenization.ipynb](tokenization.ipynb) | Start here for the interactive BPE lesson |
| [bpe.c](bpe.c) and [bpe_api.py](bpe_api.py) | C implementation and Python bindings |
| [docs](docs/) | Walkthrough of the algorithm and experiments |
| [benchmarks](benchmarks/) | Scripts, native comparison and [Quijote notebook](benchmarks/benchmarks.ipynb) |
| [benchmarks/results](benchmarks/results/) | Saved measurements and [large corpus report](benchmarks/results/scale_results.md) |
| [tests](tests/) | Correctness tests run by `make test` |
| `artifacts/` and `.scale/` | Local example outputs and the large benchmark cache |

Run the commands below from `tokenizers/` unless otherwise indicated.

## Resources 

- [Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 1: Overview, Tokenization](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1&t=4s)
- [Karpathy Tokenisation](https://www.youtube.com/watch?v=zduSFxRajkE)
- [tiktokenizer app](https://tiktokenizer.vercel.app/)
- [OpenAI tokenizer demo](https://developers.openai.com/api/docs/tokenizer)
- [tiktoken](https://github.com/openai/tiktoken)
- [BPE wikipedia](https://en.wikipedia.org/wiki/Byte-pair_encoding)
- [OpenAI GPT-2](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
- [MinBPE](https://github.com/karpathy/minbpe)
- [SentencePiece](https://github.com/google/sentencepiece)

## Implementation

bpe.c contains the implementation of a BPE tokenizer.

### Build and use

Run `uv sync` from the repository root for Python tests and benchmarks. The C
program itself needs a C11 compiler and POSIX threads. From `tokenizers/` run

```sh
make
./bpe train artifacts/quijote.bpe --vocab 4096 --threads 4 --lines ../data/el_quijote.txt
./bpe inspect artifacts/quijote.bpe
printf '¡Hola, señor Quijote! 👋' | ./bpe encode artifacts/quijote.bpe --text
./bpe encode artifacts/quijote.bpe ../data/el_quijote.txt > artifacts/book.ids
./bpe decode artifacts/quijote.bpe artifacts/book.ids | cmp - ../data/el_quijote.txt
```

The example trains on the whole book. The benchmark reserves a separate test
set. Without Make, compile with
`cc -std=c11 -O3 -pthread bpe.c -o bpe`. Run `./bpe --help` for options.
Input defaults to stdin. IDs default to headerless little-endian uint32.
Use `--text` on both encode and decode for whitespace-separated decimal IDs.
The binary stream does not store a model or document boundaries. Keep the
model digest, token offsets and document metadata alongside training shards.

The Spanish profile keeps Unicode letters and combining marks together, allows
a single leading ASCII space on words, groups numbers in runs of up to three
digits and preserves all whitespace. It uses embedded Unicode 15.0 category
tables. Invalid UTF-8 bytes form individual spans. No normalization is applied.
A token can contain only part of a character. Decode a sequence to bytes
before interpreting it as UTF-8.

`--lines` trains on independent records without LF delimiters. This also lets
threads split and hash records in parallel. Omit it to train on one continuous
stream including newlines. Pair selection and updates are deterministic and
serial. The target vocabulary includes byte and special IDs. Training can stop
early if no pair reaches `--min-freq` (default 2). For the exact notebook setup run

```sh
./bpe train artifacts/notebook.bpe --raw --vocab 306 --min-freq 1 --no-specials ../data/el_quijote.txt
./bpe inspect artifacts/notebook.bpe --merges
```

### Control tokens

Byte IDs occupy 0–255. Default control IDs are 256 for `<|bos|>`, 257 for
`<|eos|>` and 258 for `<|pad|>`. Set your own spellings with repeated
`--special STRING` at training time, or pass `--no-specials`. Up to 64 distinct
nonempty spellings are supported. A control ID is never inserted automatically.

- By default all marker text is ordinary input. For LLM data, encode untrusted
  content this way, then insert the desired control IDs directly.
- `--strict` rejects registered markers outside the allowlist. `--allow 257`
  recognizes EOS. Repeat `--allow` or use `--allow-all` for trusted input.
  The earliest, longest registered spelling wins. Allowed markers form hard
  boundaries during training and encoding. Disallowed spellings remain literal
  unless strict mode is enabled.
- Decoding renders markers literally. `--skip-special` drops only control IDs.
  Ordinary tokens that spell the same text remain unchanged.

```sh
printf 'fin<|eos|>' | ./bpe encode artifacts/quijote.bpe --allow 257 --strict --text
```

### Embedding in C

Define `BPE_NO_MAIN` and include `bpe.c` once at the beginning of a translation
unit. The [Python adapter](bpe_api.py) also demonstrates the shared library ABI.

```c
#define BPE_NO_MAIN
#include "bpe.c"

int main(void) {
    Bpe *model = NULL;
    BpeBuffer ids = {0}, bytes = {0};
    const char text[] = "¿Qué tal?";
    int err = bpe_load(&model, "artifacts/quijote.bpe");
    if (!err)
        err = bpe_encode(model, (BpeInput){text, sizeof(text)-1}, (BpePolicy){0}, &ids);
    if (!err)
        err = bpe_decode(model, (BpeInput){ids.data, ids.n}, 0, &bytes);
    if (!err)
        fwrite(bytes.data, 1, bytes.n, stdout);
    else
        fprintf(stderr, "%s\n", bpe_error(err));
    bpe_release(&ids);
    bpe_release(&bytes);
    bpe_free(model);
    return err;
}
```

Use `bpe_train` with an array of independent records and a `BpeConfig`, or
`bpe_load` to share a read-only model. `bpe_batch` accepts one input and one
output buffer per record, preserves order and starts up to the requested
number of workers per call. Use sufficiently large batches to amortize startup.
The policy mask uses bit `id - 256`. All lengths count elements. Decode input
must be aligned native uint32 IDs. Keep inputs alive until the call returns.
Use separate zero-initialized buffers for bytes and IDs and reuse each only for
its original element type. Free buffers even after errors. `bpe_token` returns
a borrowed view valid while the model lives.

**Limits.** The CLI reads all input into memory. Training deduplicates spans
and indexes their adjacent pairs, so memory also grows with unique text and
pair diversity. There is no out-of-core trainer. Limit training to fewer than
2³²−1 unique span bytes, 2²² vocabulary entries, 1 MiB per learned token and
1 GiB of expanded token bytes. Limit individual encoding spans to 2³²−1 bytes.
Treat model files as trusted artifacts. Their checksum detects accidental
corruption. Save the original model and its SHA-256 with every dataset.

### Verify and benchmark

```sh
make test
make sanitize
make bench
# Shorter sweep with its own output files
../.venv/bin/python benchmarks/benchmark.py --forms NFD --threads 1 4 --batch 256 --vocab 4096 --samples 3 --output /tmp/bpe-run.csv
```

The [benchmark notebook](benchmarks/benchmarks.ipynb) reads the saved CSV and JSON.
The driver trains C and SentencePiece BPE on the first 1,925 lines, skipping
empty records for both, then benchmarks the remaining 261 lines. NFD and NFC
use the same passages. SentencePiece uses identity normalization, byte
fallback, preserved whitespace and an 8,192-byte training line limit. Its
starting alphabet, reserved IDs and splitting rules differ from C's.

The pretrained GPT-2 and cl100k_base encodings may require a one-time download
by tiktoken. The matched tiktoken comparison uses C's ranks and checks held-out
IDs before timing. Each model decodes its own precomputed IDs. All full-text
round trips are checked. Python-facing runs materialize lists of IDs and
strings. C-native times the batch call with prepared input and reusable output
buffers. Training includes model serialization. The CSV gives median warm
timings, first-call and individual samples, throughput, speedup and compression.
Batch size 1 is measured only with one worker. Timings on this small, repeated
workload are machine-specific. Validate on a larger representative corpus
before choosing an LLM vocabulary or estimating production throughput.

### Memory stress check

On this arm64 Mac, training an 8,192-ID model with eight threads on 20 copies
of the book (21.2 MB) peaked at 56 MiB of process RSS. Adding 200,000 randomly
generated ten-letter strings raised the file size to 23.8 MB and peak RSS to
188 MiB. Both inputs produced identical model files between one and eight
threads for the same input and passed byte-for-byte round trips. This synthetic
test illustrates the effect of unique spans. Measure memory on a sample of
your own data before scaling up.

### Large corpus benchmark

[Results by domain](benchmarks/results/scale_results.md) · [Inference samples](benchmarks/results/scale_results.csv) ·
[Training, scanner samples, input hashes and versions](benchmarks/results/scale_results.json)

Run `make bench-scale` here after `uv sync` at the repository root. This
requires curl, a C compiler and a recent Rust toolchain with Cargo (edition
2024). Allow several GB of disk and RAM. Public inputs, extracted source,
build products and models stay in the ignored `.scale/` directory.
The command uses cached downloads and replaces the scale results. To rerun
only inference with existing models, run `../.venv/bin/python benchmarks/scale_bench.py`
then `../.venv/bin/python benchmarks/scale_report.py`. Tatoeba and cities.json can change.
Compare SHA-256 values before comparing runs across machines.

**Training.** Both learners read the same lines from
[OPUS Europarl v8](https://opus.nlpl.eu/Europarl/), excluding blank lines,
line delimiters and records over 8,192 bytes. We take 40 MB per language
(Spanish, English, French, German and Polish) before removing LF. The separate
1 GB training stress test takes 227.5 MB per language except Polish (90 MB)
after removing LF. These are overlapping prefixes. Only the smaller training
set supplies the inference models. Each fresh process times one fit and
serialization with one worker. Peak RSS includes the interpreter, loaded
rows, API conversions and trainer. The pre-fit column is a high-water mark
before fitting. SentencePiece has its own splitting rules and alphabet, so
the training comparison measures the cost of fitting two different models.

**Held-out inputs.** [Tatoeba exports](https://downloads.tatoeba.org/exports/per_language/)
supply Spanish, English and a mix of French, German, Russian, Japanese,
Arabic and Mandarin. Exact sentence matches to stripped training lines
are excluded. Source concatenates UTF-8 Python, C and header files from
[CPython 3.12.8](https://github.com/python/cpython/tree/v3.12.8).
JSON uses [cities.json](https://github.com/lutangar/cities.json) as downloaded.
These are five large documents, not a short-request latency benchmark.

**Inference.** One worker, three timed passes by default, rotating order.
Each implementation first checks every ID and decoded byte or string on
the full inputs. All use the C model's ranks. The Python path converts
strings to lists of integers and back, using ordinary sequential tiktoken
calls. The native driver builds the pinned
[tiktoken 0.14.0](https://github.com/openai/tiktoken/tree/0.14.0)
source with a Rust example that can call its private byte decoder. Both
native paths consume prepared input and allocate and drop fresh output
on each call. C uses its own scanner and tiktoken uses the equivalent
custom regex in benchmark.py. This tests that specific pattern and model,
not pretrained GPT encodings or merge speed in isolation.

**Diagnostics.** The native no-whole case temporarily disables the
whole-span lookup on the same loaded model. The table stays allocated.
Scanner-only calls accumulate a count and rolling checksum of span lengths
and check that both agree. Their costs can differ from the cost of scanning
within an encode call, so avoid subtracting them to estimate merge time.
