# How our byte-pair tokenizer works and why it benchmarks well

**The short explanation.** We taught a tokenizer which bytes tend to occur together.
Then we gave our C code and tiktoken the same learned vocabulary and checked
that both produced exactly the same token IDs. At 128K, C encoded 113.5 MB
in about 1.04 seconds versus 3.40 seconds for tiktoken. The largest clue
is how they split text into pieces before merging. C walks the characters
directly. tiktoken runs our custom regular expression. C also skips merging
when it recognizes an entire piece.

These numbers describe large documents on one machine using one worker.
[See every measurement by domain](../benchmarks/results/scale_results.md) or
[jump to the experiment](../#what-we-measured).

## Learn BPE with three words

Byte-pair encoding (BPE) starts with one token for each possible byte.
A **token** is a byte sequence with an integer ID. A **merge** creates a
new token by joining two adjacent tokens. Its **rank** determines when to
apply it. In this implementation the new ID is also the rank. Lower learned
IDs take priority.

Try this from the repository root. The temporary model lives in the ignored
benchmark directory. No corpus download is required.

```sh
cd tokenizers
make all
mkdir -p .scale
printf 'casa\ncasa\ncama\n' | ./bpe train .scale/tutorial.bpe --lines --vocab 262
./bpe inspect .scale/tutorial.bpe --merges
printf 'casa cama' | ./bpe encode .scale/tutorial.bpe --text
```

The model starts with 256 byte IDs and three reserved control IDs. A target
of 262 therefore leaves room for three merges. Each line is independent.

| Step | What the trainer sees | What it learns |
|---|---|---|
| 1 | `c a s a` twice, `c a m a` once | `c + a → ca` occurs three times. Assign ID 259. |
| 2 | `ca s a` twice, `ca m a` once | `ca + s` and `s + a` both occur twice. The earlier pair wins. Assign `cas` ID 260. |
| 3 | `cas a` twice, `ca m a` once | `cas + a → casa` occurs twice. Assign ID 261. |

Now encode `casa cama`. The output is **261 32 259 109 97**.

| ID | Bytes interpreted as text | Reason |
|---:|---|---|
| 261 | `casa` | All three learned merges apply, or the whole piece matches directly. |
| 32 | space | The scanner attaches it to the following word, but the model never learned a merge with that space. |
| 259 | `ca` | The first learned rule applies inside `cama`. |
| 109 | `m` | No remaining rule joins it to either neighbor. |
| 97 | `a` | The final byte stays separate. |

**Training chooses the most frequent pair. Encoding follows the rules
already learned.** Encoding never recomputes frequencies on the test text.
Decoding simply concatenates each ID's stored bytes. It has no need to
replay the merge history.

The example uses ASCII to make the IDs easy to follow. In UTF-8, `á` is
two bytes (195 and 161). A token may end halfway through it. Join the bytes
before decoding them as Unicode. This also explains why vocabulary size,
token count and character count are three different quantities.

## Follow the implementation

Open [bpe.c](../bpe.c) and search for the function names below.

### 1. Split into spans

A **span** is a run of input bytes within which merges are allowed.
For example, the default scanner splits `Hola mundo! 12345` into
`["Hola", " mundo", "!", " ", "123", "45"]`. No merge crosses a boundary.
A span can become one token or many.

`scan` handles optional control markers. `ordinary` and `classify` group
letters, marks, numbers, whitespace and symbols. ASCII has a short path.
Other characters use embedded Unicode tables. The name “Spanish” identifies
a set of splitting rules. There is no language detector or dictionary.
The scanner preserves the original bytes and does no Unicode normalization.

### 2. Train without repeatedly scanning the book

- `collect` and `intern` store each distinct span with a frequency.
  In the example, one copy of `casa` with weight two contributes twice
  to every pair count. This saves work when the same spans recur.
- `init_pairs` links neighboring symbols and indexes where each pair occurs.
  A heap keeps the highest-frequency pair at the top. `better` resolves
  ties by first position.
- `learn` replaces occurrences of the winner. For `L A B R → L AB R`,
  only the three old edges and two new edges can change. `edge` updates
  their counts and `flush_pairs` restores the heap ordering. Overlapping
  matches such as `aa` in `aaa` are handled left to right.
- `add_rule` saves the new ID, its two parents and its expanded bytes.
  Training stops at the requested vocabulary or when no eligible pair
  remains. The default minimum frequency is two.

The trade-off is memory. The trainer keeps occurrence lists and pair
statistics. Many unique strings can be much more expensive than repeated
prose of the same byte length. The current trainer also keeps its inputs
in memory.

### 3. Encode and decode

`encode_span` first tries to recognize a complete learned span longer than
two bytes. It checks both length and bytes after the hash lookup, so a hash
collision alone cannot produce a match. On a miss it starts with byte IDs.

For spans up to 48 bytes, the fallback repeatedly scans adjacent pairs for
the earliest learned rule. `rank_of` uses a direct 256 × 256 table for two
byte IDs and a hash table for larger IDs. For longer spans, `encode_long`
uses a heap of candidates and links between surviving symbols. It discards
outdated candidates as neighbors change. This avoids repeatedly scanning
a long span from the beginning.

`bpe_decode` validates IDs, calculates the required output length, reserves
space and copies token bytes. Because the model already stores each token's
expanded bytes, decoding avoids both the scanner and the merge search.

## What we measured

The original [Quijote notebook](../benchmarks/benchmarks.ipynb) explores batching,
threads and normalization on a small excerpt. Its C-native path reuses
output buffers, and tiktoken's Python batch path creates a thread pool.
Those numbers include different costs. The [large experiment](../benchmarks/results/scale_results.md)
asks how long each implementation takes to process the same large documents.

| Decision | Why it matters |
|---|---|
| Train on 198.7 MB of Europarl at 32,768, 65,536 and 131,072 IDs | Measures how vocabulary size affects speed and compression on fixed inputs. |
| Test on 113.5 MB from Tatoeba, CPython and cities.json | Changes the source and domain. Exact Tatoeba sentence matches to training lines are removed. Common words can still recur. |
| Build tiktoken from the C vocabulary and a matching split pattern | Both engines must produce the same IDs. Every document also has to decode exactly. |
| Use one document per domain and one worker | Removes thread-pool and small-batch effects. Short interactive requests may behave differently. |
| Compare Python with Python | Both return ordinary integer lists or strings. Conversion and disposal of results are timed. |
| Compare native C with native Rust | Both receive prepared inputs, allocate fresh output and release it during timing. Model loading and file I/O are excluded. |
| Check outputs first, then rotate order over three passes | Measures warm throughput. Three timings give limited evidence about small differences. |
| Fit a second 128K model on 1 GB per trainer | Tests training time and memory at a larger size. These models do not supply the inference results. |

SentencePiece participates in the training comparison. It learns different
tokens under different rules. tiktoken participates in the matched inference
comparison because it accepts our learned byte ranks. The results do not
establish how a stock GPT encoding performs.

## Read the numbers yourself

Find the three rows beginning `native,131072,Spanish,C,encode` in the
[raw CSV](../benchmarks/results/scale_results.csv). They contain 18,000,024 bytes, 4,711,441
tokens and times of 0.19003, 0.19448 and 0.19810 seconds.

- **Throughput** is input MB divided by median seconds.
  18.000024 / 0.19448 ≈ **92.6 MB/s**. One MB is one million bytes.
- **Compression** here means bytes per token.
  18,000,024 / 4,711,441 ≈ **3.82**. Higher means fewer tokens for that
  same input. It says nothing about the size of the serialized model.
- **Speedup** is competitor time divided by C time. Equivalently,
  92.6 / 39.5 ≈ **2.34×** for Spanish. That means about 57% less elapsed time.
- **Total throughput** divides total bytes by the sum of the five median
  times. Averaging the five MB/s values would give a different result.

For the complete 128K native workload, C reached 109.3 MB/s and tiktoken
33.4 MB/s. The Python paths reached 77.2 and 29.3 MB/s. Python conversion
costs narrow the gap. Both comparisons favor C on these inputs.

## Which optimizations matter?

**Whole-span lookup.** We temporarily disable the lookup on the same loaded
model and require identical IDs. At 128K, enabling it reduces the aggregate
time from 1.388 to 1.038 seconds. The saving is
`1 − enabled_time / disabled_time`, or **25.2%**. English saves 45.4%.
JSON takes 4.4% longer with lookup. One possible reason is the cost of
probing for spans that rarely match. We did not measure hit rates, so that
explanation remains a hypothesis. This test leaves the table allocated
and cannot tell us how much RAM removing it would save.

**Splitting.** We run the C scanner and the tiktoken regex separately,
checking the span count and a rolling checksum of span lengths. Across
the five documents, splitting takes 455 ms in C versus 2,118 ms in Rust.
That is a strong reason to investigate the regex. The diagnostic has a
different loop from normal encoding. Subtracting these times from full
encoding would give an unreliable estimate of merge time. A direct
merge-only test would feed both implementations identical pre-split spans.

**Memory.** At 1 GB and 128K, C takes 16.84 s and peaks at 4.82 GiB.
SentencePiece takes 38.27 s and peaks at 5.25 GiB. Each fresh process
already reached about 1.51 GiB before fitting. Peak RSS is the largest
resident memory footprint observed for the process, including Python,
input rows and conversion buffers. Subtracting two peaks does not isolate
the trainer's allocations. Each fit was measured once. Treat small
differences between vocabulary sizes cautiously.

## Questions worth asking when presenting this

**Is C inherently faster than Rust?** This experiment compares two programs
with different scanners, tables and allocation strategies. A language
comparison would require holding those choices constant.

**Does a faster tokenizer make a better LLM?** Speed helps preprocessing.
Vocabulary quality also affects sequence length. At 128K we get 3.82
bytes/token on Spanish and 1.39 on the multilingual mix. That mix includes
scripts absent from the training languages. To choose a production
vocabulary, compare token counts across candidate models on the same
representative texts and evaluate downstream model quality.

**What can we confidently claim?** On this machine, for five large documents
and matched IDs, the C implementation encoded about 3× faster natively
across the three vocabulary sizes. The scanner is a major difference.
Whole-span lookup helps overall, with a measurable exception on JSON.
The experiment does not isolate the speed of the merge algorithm.

## Reproduce or audit the experiment

See [setup, dataset links and commands](../README.md#large-corpus-benchmark).
Run `make bench-scale` from this directory for the full experiment.
For a quick audit of existing local samples, run
`../.venv/bin/python benchmarks/scale_report.py`. It validates the cached inputs and
measurement matrix and rewrites the results without timing anything.

| File | What to inspect |
|---|---|
| [scale_data.py](../benchmarks/scale_data.py) | Download URLs, record filters, language budgets and hashes |
| [scale_train.py](../benchmarks/scale_train.py) | Process isolation, timer boundaries and RSS units |
| [benchmark.py](../benchmarks/benchmark.py) | Shared regex, rank conversion and SentencePiece settings |
| [bpe_api.py](../bpe_api.py) | Python conversion to C arrays and back |
| [scale_bench.py](../benchmarks/scale_bench.py) | Python timings and native build |
| [scale_native.rs](../benchmarks/scale_native.rs) and [scale_native.c](../benchmarks/scale_native.c) | Rust and C calls, equality checks, scanner timing and lookup switch |
| [scale_report.py](../benchmarks/scale_report.py) | Aggregation formulas and report generation |
| [scale_results.json](../benchmarks/results/scale_results.json) | Machine and library versions, hashes, training and scanner samples |
