CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
PYTHON ?= ../.venv/bin/python
.PHONY: all test bench sanitize clean
all: bpe libbpe.so | artifacts

artifacts:
	mkdir -p $@

bpe: bpe.c
	$(CC) $(CFLAGS) -pthread $< -o $@

libbpe.so: bpe.c
	$(CC) $(CFLAGS) -pthread -DBPE_NO_MAIN -fPIC -shared $< -o $@

test: all
	$(PYTHON) tests/test_bpe.py

bench: all
	$(PYTHON) benchmarks/benchmark.py

sanitize: bpe.c libbpe.so | artifacts
	$(CC) -std=c11 -pthread -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer $< -o artifacts/bpe-sanitize
	BPE_CLI=./artifacts/bpe-sanitize $(PYTHON) tests/test_bpe.py

clean:
	$(RM) bpe artifacts/bpe-sanitize libbpe.so

.PHONY: bench-scale
bench-scale: all
	$(PYTHON) benchmarks/scale_data.py --download
	$(PYTHON) benchmarks/scale_train.py
	$(PYTHON) benchmarks/scale_bench.py
	$(PYTHON) benchmarks/scale_report.py
