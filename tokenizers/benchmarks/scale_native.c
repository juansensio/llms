#define BPE_NO_MAIN
#include "../bpe.c"

/* Single-threaded benchmark only. Keep the model and its layout identical. */
int bench_encode(Bpe *m, BpeInput in, int disable, BpeBuffer *out) {
    size_t saved = m->whole.n;
    if (disable)
        m->whole.n = 0;
    int status = bpe_encode(m, in, (BpePolicy){0}, out);
    m->whole.n = saved;
    return status;
}

static int count_span(void *ctx, const Byte *s, size_t n, Id id) {
    (void)s;
    (void)id;
    uint64_t *stats = ctx;
    stats[0]++;
    stats[1] = stats[1] * 31 + n;
    return 0;
}

int bench_scan(const Bpe *m, BpeInput in, uint64_t stats[2]) {
    return scan(m, in, (BpePolicy){0}, count_span, stats);
}
