# Single-thread BPE results

Throughput uses decimal MB/s. Each cell uses the median time per document. Totals divide all bytes by the sum of those medians. Speedup is tiktoken time divided by C time. See [methodology](../../README.md#large-corpus-benchmark) for scope and sources.

## Native

| Vocab | Domain | Bytes/token | C encode | tiktoken encode | Speedup | C decode | tiktoken decode | Speedup |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 32K | Spanish | 3.28 | 70.9 | 34.7 | 2.05× | 459.5 | 272.8 | 1.68× |
| 32K | English | 3.19 | 99.4 | 36.9 | 2.70× | 466.6 | 281.8 | 1.66× |
| 32K | Multilingual | 1.37 | 95.7 | 44.3 | 2.16× | 558.3 | 375.4 | 1.49× |
| 32K | Source | 1.65 | 101.4 | 25.5 | 3.98× | 451.4 | 303.7 | 1.49× |
| 32K | JSON | 1.49 | 123.3 | 25.5 | 4.83× | 542.6 | 429.4 | 1.26× |
| 32K | Total | 1.89 | 95.7 | 32.3 | 2.96× | 490.7 | 320.6 | 1.53× |
| 64K | Spanish | 3.57 | 80.5 | 37.2 | 2.17× | 481.6 | 278.2 | 1.73× |
| 64K | English | 3.41 | 117.2 | 40.3 | 2.91× | 495.9 | 292.1 | 1.70× |
| 64K | Multilingual | 1.38 | 102.6 | 45.5 | 2.25× | 577.4 | 378.0 | 1.53× |
| 64K | Source | 1.69 | 102.6 | 25.4 | 4.03× | 457.4 | 301.9 | 1.51× |
| 64K | JSON | 1.54 | 119.1 | 25.0 | 4.77× | 550.5 | 425.2 | 1.29× |
| 64K | Total | 1.95 | 103.2 | 33.2 | 3.11× | 507.9 | 324.4 | 1.57× |
| 128K | Spanish | 3.82 | 92.6 | 39.5 | 2.34× | 492.3 | 279.3 | 1.76× |
| 128K | English | 3.56 | 133.2 | 42.2 | 3.16× | 510.1 | 300.0 | 1.70× |
| 128K | Multilingual | 1.39 | 106.6 | 44.2 | 2.41× | 574.5 | 363.2 | 1.58× |
| 128K | Source | 1.76 | 101.9 | 25.1 | 4.05× | 452.6 | 296.6 | 1.53× |
| 128K | JSON | 1.76 | 117.5 | 24.8 | 4.74× | 584.8 | 439.5 | 1.33× |
| 128K | Total | 2.05 | 109.3 | 33.4 | 3.27× | 515.5 | 324.0 | 1.59× |

## Python

| Vocab | Domain | Bytes/token | C encode | tiktoken encode | Speedup | C decode | tiktoken decode | Speedup |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 32K | Spanish | 3.28 | 56.1 | 30.4 | 1.85× | 242.6 | 158.0 | 1.54× |
| 32K | English | 3.19 | 75.5 | 32.2 | 2.35× | 271.0 | 168.7 | 1.61× |
| 32K | Multilingual | 1.37 | 76.2 | 38.2 | 1.99× | 213.2 | 142.4 | 1.50× |
| 32K | Source | 1.65 | 64.0 | 21.8 | 2.94× | 192.6 | 127.4 | 1.51× |
| 32K | JSON | 1.49 | 80.2 | 22.0 | 3.64× | 228.6 | 142.9 | 1.60× |
| 32K | Total | 1.89 | 69.6 | 27.9 | 2.49× | 225.3 | 146.0 | 1.54× |
| 64K | Spanish | 3.57 | 63.7 | 32.6 | 1.96× | 251.7 | 167.6 | 1.50× |
| 64K | English | 3.41 | 84.5 | 35.2 | 2.40× | 293.2 | 178.6 | 1.64× |
| 64K | Multilingual | 1.38 | 76.9 | 38.9 | 1.98× | 216.6 | 142.2 | 1.52× |
| 64K | Source | 1.69 | 67.7 | 22.3 | 3.03× | 198.2 | 131.0 | 1.51× |
| 64K | JSON | 1.54 | 78.5 | 21.5 | 3.65× | 232.9 | 143.4 | 1.62× |
| 64K | Total | 1.95 | 73.9 | 28.9 | 2.56× | 233.2 | 150.1 | 1.55× |
| 128K | Spanish | 3.82 | 63.5 | 31.5 | 2.01× | 250.4 | 156.3 | 1.60× |
| 128K | English | 3.56 | 96.6 | 37.2 | 2.60× | 297.6 | 183.7 | 1.62× |
| 128K | Multilingual | 1.39 | 85.6 | 40.8 | 2.10× | 220.5 | 144.6 | 1.52× |
| 128K | Source | 1.76 | 67.2 | 22.2 | 3.03× | 205.9 | 132.0 | 1.56× |
| 128K | JSON | 1.76 | 77.4 | 21.9 | 3.53× | 257.0 | 157.2 | 1.64× |
| 128K | Total | 2.05 | 77.2 | 29.3 | 2.64× | 240.6 | 152.4 | 1.58× |

## Whole-span lookup and splitting

Each percentage is the fraction of native encode time saved by enabling lookup. Negative means lookup took longer. The last two columns time splitting alone, in milliseconds, independent of vocabulary.

| Domain | 32K | 64K | 128K | C scan | tiktoken scan |
|:---|---:|---:|---:|---:|---:|
| Spanish | +18.1% | +26.8% | +37.2% | 75.4 | 279.8 |
| English | +29.4% | +37.7% | +45.4% | 108.6 | 458.6 |
| Multilingual | +5.4% | +10.6% | +15.5% | 132.5 | 309.2 |
| Source | +6.8% | +8.8% | +11.5% | 97.0 | 671.7 |
| JSON | -6.9% | -9.1% | -4.4% | 41.9 | 398.8 |
| Total | +13.8% | +19.1% | +25.2% | 455.4 | 2118.3 |

## Training

One fit and save per process. Memory includes Python and input rows.

| Trainer | MB | Vocab | Seconds | Pre-fit peak MiB | Peak MiB |
|:---|---:|---:|---:|---:|---:|
| C | 198.7 | 32768 | 3.63 | 352 | 1187 |
| C | 198.7 | 65536 | 3.99 | 352 | 1198 |
| C | 198.7 | 131072 | 3.80 | 352 | 1204 |
| SentencePiece | 198.7 | 32768 | 7.84 | 352 | 1523 |
| SentencePiece | 198.7 | 65536 | 8.06 | 352 | 1552 |
| SentencePiece | 198.7 | 131072 | 8.28 | 352 | 1582 |
| C | 1000.0 | 131072 | 16.84 | 1542 | 4937 |
| SentencePiece | 1000.0 | 131072 | 38.27 | 1542 | 5372 |
