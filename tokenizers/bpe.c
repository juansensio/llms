/*
 * Byte-pair encoding, C11 + POSIX. Build with -O3 -pthread.
 * Define BPE_NO_MAIN to embed this file. Public operations return 0 on success.
 * Inputs are borrowed. Zero-initialize output buffers, reuse them across calls,
 * and release them with bpe_release. Sizes are in elements (bytes or uint32 IDs).
 * Loaded models are immutable and may be shared across threads.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint32_t Id;
typedef unsigned char Byte;
typedef struct {
    const void *data;
    size_t n;
} BpeInput;
typedef struct {
    void *data;
    size_t n, cap;
} BpeBuffer;
typedef struct {
    uint64_t allow;
    int reject_other;
} BpePolicy;
typedef struct Bpe Bpe;
typedef struct {
    Id vocab, nspecial;
    const char *const *special;
    uint64_t min_freq;
    int spanish;
    BpePolicy policy;
} BpeConfig;

enum {
    BPE_OK,
    BPE_ARGUMENT,
    BPE_MEMORY,
    BPE_LIMIT,
    BPE_SPECIAL,
    BPE_ID,
    BPE_IO,
    BPE_FORMAT,
    BPE_THREAD
};
const char *bpe_error(int e) {
    static const char *const msg[] = {"ok",
                                      "invalid argument",
                                      "out of memory",
                                      "size limit exceeded",
                                      "disallowed special token",
                                      "unknown token ID",
                                      "I/O error",
                                      "invalid model",
                                      "worker creation failed"};
    return (unsigned)e < sizeof(msg) / sizeof(*msg) ? msg[e] : "internal error";
}
void bpe_release(BpeBuffer *b) {
    free(b->data);
    *b = (BpeBuffer){0};
}
#define TRY(x)                                                                                     \
    do {                                                                                           \
        int status_ = (x);                                                                         \
        if (status_)                                                                               \
            return status_;                                                                        \
    } while (0)
#define PUSH(buf, T, value)                                                                        \
    do {                                                                                           \
        TRY(reserve((buf), (buf)->n + 1, sizeof(T)));                                              \
        ((T *)(buf)->data)[(buf)->n++] = (value);                                                  \
    } while (0)
static int reserve(BpeBuffer *b, size_t n, size_t width) {
    if (n <= b->cap)
        return 0;
    if (n > SIZE_MAX / width)
        return BPE_LIMIT;
    size_t cap = b->cap ? b->cap : 16;
    while (cap < n) {
        if (cap > SIZE_MAX / width / 2) {
            cap = n;
            break;
        }
        cap *= 2;
    }
    void *p = realloc(b->data, cap * width);
    if (!p)
        return BPE_MEMORY;
    b->data = p;
    b->cap = cap;
    return 0;
}

#define MAX_VOCAB (1u << 22)
#define MAX_PIECE (1u << 20)
#define MAX_POOL (1u << 30)
typedef struct {
    Id offset, len, left, right;
} Token;
typedef struct {
    uint64_t key;
    Id value;
} Slot;
typedef struct {
    Slot *slots;
    size_t cap, n;
} Map;
struct Bpe {
    Id n, ns, limit;
    int spanish;
    Token *tokens;
    BpeBuffer pool;
    Map ranks, whole;
    Id byte_rank[256 * 256];
    uint8_t initial[256];
};
static uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
static uint64_t pairkey(Id a, Id b) {
    return ((uint64_t)a << 32) | b;
}
static Slot *lookup(Map *m, uint64_t key) {
    size_t i = mix(key) & (m->cap - 1);
    while (m->slots[i].value && m->slots[i].key != key)
        i = (i + 1) & (m->cap - 1);
    return m->slots + i;
}
static int grow(Map *m) {
    if (m->n * 10 < m->cap * 7)
        return 0;
    size_t cap = m->cap ? m->cap * 2 : 64;
    if (cap <= m->cap || cap > SIZE_MAX / sizeof(Slot))
        return BPE_LIMIT;
    Slot *s = calloc(cap, sizeof(*s));
    if (!s)
        return BPE_MEMORY;
    Map old = *m;
    m->slots = s;
    m->cap = cap;
    for (size_t i = 0; i < old.cap; i++)
        if (old.slots[i].value)
            *lookup(m, old.slots[i].key) = old.slots[i];
    free(old.slots);
    return 0;
}
static const Byte *piece(const Bpe *m, Id id) {
    return (const Byte *)m->pool.data + m->tokens[id].offset;
}
Id bpe_vocab(const Bpe *m) {
    return m->n;
}
int bpe_token(const Bpe *m, Id id, BpeInput *out) {
    if (!m || !out)
        return BPE_ARGUMENT;
    if (id >= m->n)
        return BPE_ID;
    *out = (BpeInput){piece(m, id), m->tokens[id].len};
    return 0;
}
void bpe_free(Bpe *m) {
    if (!m)
        return;
    free(m->tokens);
    free(m->ranks.slots);
    free(m->whole.slots);
    bpe_release(&m->pool);
    free(m);
}
static int add_literal(Bpe *m, const Byte *p, size_t n) {
    if (!n || n > MAX_PIECE || m->n >= m->limit || m->pool.n + n > MAX_POOL)
        return BPE_LIMIT;
    if (m->n >= 256) {
        for (Id i = 256; i < m->n; i++)
            if (m->tokens[i].len == n && !memcmp(piece(m, i), p, n))
                return BPE_ARGUMENT;
        m->initial[*p] = 1;
    }
    TRY(reserve(&m->pool, m->pool.n + n, 1));
    m->tokens[m->n++] = (Token){(Id)m->pool.n, (Id)n, 0, 0};
    memcpy((Byte *)m->pool.data + m->pool.n, p, n);
    m->pool.n += n;
    return 0;
}
static int setup(Bpe **out, Id limit, Id ns, int spanish) {
    if (ns > 64 || limit < 256 + ns || limit > MAX_VOCAB || (unsigned)spanish > 1)
        return BPE_ARGUMENT;
    Bpe *m = *out = calloc(1, sizeof(*m));
    if (!m)
        return BPE_MEMORY;
    m->limit = limit;
    m->ns = ns;
    m->spanish = spanish;
    m->tokens = calloc(limit, sizeof(Token));
    if (!m->tokens)
        return BPE_MEMORY;
    TRY(grow(&m->ranks));
    for (Id i = 0; i < 256; i++) {
        Byte c = (Byte)i;
        TRY(add_literal(m, &c, 1));
    }
    return 0;
}
static int special(const Bpe *m, Id i) {
    return i >= 256 && i < 256 + m->ns;
}
static uint64_t span_hash(const Byte *s, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; i++)
        h = (h ^ s[i]) * UINT64_C(1099511628211);
    return h;
}
static int add_rule(Bpe *m, Id a, Id b) {
    if (a >= m->n || b >= m->n || special(m, a) || special(m, b) || m->n >= m->limit)
        return BPE_FORMAT;
    TRY(grow(&m->ranks));
    uint64_t key = pairkey(a, b);
    Slot *s = lookup(&m->ranks, key);
    if (s->value)
        return BPE_FORMAT;
    Id na = m->tokens[a].len, nb = m->tokens[b].len;
    if (na + nb > MAX_PIECE || m->pool.n + na + nb > MAX_POOL)
        return BPE_LIMIT;
    TRY(reserve(&m->pool, m->pool.n + na + nb, 1));
    Byte *p = (Byte *)m->pool.data + m->pool.n;
    memcpy(p, piece(m, a), na);
    memcpy(p + na, piece(m, b), nb);
    if (a < 256 && b < 256)
        m->byte_rank[256 * a + b] = m->n;
    if (m->spanish && na + nb > 2) {
        /* An entire learned span has already undergone all lower-ranked
         * merges. Verify the bytes on lookup, falling back on collisions. */
        TRY(grow(&m->whole));
        uint64_t hash = span_hash(p, na + nb);
        Slot *hit = lookup(&m->whole, hash);
        if (!hit->value) {
            *hit = (Slot){hash, m->n};
            m->whole.n++;
        }
    }
    *s = (Slot){key, m->n};
    m->ranks.n++;
    m->tokens[m->n++] = (Token){(Id)m->pool.n, na + nb, a, b};
    m->pool.n += na + nb;
    return 0;
}

/* Scanner. Classes for Unicode 15.0 are embedded at the end of the file. */
enum { SYMBOL, LETTER, MARK, NUMBER, SPACE, INVALID };
static unsigned category(unsigned cp);
static unsigned classify(const Byte *s, size_t n, size_t *width) {
    unsigned c = s[0];
    *width = 1;
    if (c < 128) {
        if ((c | 32u) >= 'a' && (c | 32u) <= 'z')
            return LETTER;
        if (c >= '0' && c <= '9')
            return NUMBER;
        return c == ' ' || (c >= 9 && c <= 13) ? SPACE : SYMBOL;
    }
    if (c < 194 || c > 244)
        return INVALID;
    unsigned w = c < 224 ? 2 : c < 240 ? 3 : 4;
    if (n < w)
        return INVALID;
    unsigned cp = c & (127u >> w);
    for (unsigned i = 1; i < w; i++) {
        if ((s[i] & 192) != 128)
            return INVALID;
        cp = (cp << 6) | (s[i] & 63);
    }
    if ((w == 3 && cp < 2048) || (w == 4 && cp < 65536) || cp > 0x10ffff ||
        (cp >= 0xd800 && cp <= 0xdfff))
        return INVALID;
    *width = w;
    return category(cp);
}
typedef int (*Visitor)(void *, const Byte *, size_t, Id);
static int ordinary(const Bpe *m, const Byte *s, size_t n, Visitor visit, void *ctx) {
    if (!n)
        return 0;
    if (!m->spanish)
        return visit(ctx, s, n, 0);
    size_t i = 0, w;
    while (i < n) {
        size_t start = i;
        unsigned cls = classify(s + i, n - i, &w);
        i += w;
        if (cls == SPACE && s[start] == ' ' && i < n) {
            unsigned next = classify(s + i, n - i, &w);
            if (next == LETTER) {
                cls = LETTER;
                i += w;
            }
        }
        unsigned count = 1;
        while (i < n && cls != INVALID) {
            unsigned next = classify(s + i, n - i, &w);
            if (next != cls && !(cls == LETTER && next == MARK))
                break;
            if (cls == NUMBER && count == 3)
                break;
            if (cls == SPACE && s[i] == ' ' && i + 1 < n) {
                size_t tmp;
                if (classify(s + i + 1, n - i - 1, &tmp) == LETTER)
                    break;
            }
            i += w;
            count++;
        }
        TRY(visit(ctx, s + start, i - start, 0));
    }
    return 0;
}
static int scan(const Bpe *m, BpeInput in, BpePolicy policy, Visitor visit, void *ctx) {
    const Byte *s = in.data;
    if (!in.n)
        return 0;
    if (!s)
        return BPE_ARGUMENT;
    size_t start = 0;
    if (m->ns && (policy.allow || policy.reject_other)) {
        for (size_t i = 0; i < in.n;) {
            size_t best = 0;
            Id id = 0;
            if (m->initial[s[i]])
                for (Id j = 256; j < 256 + m->ns; j++) {
                    size_t n = m->tokens[j].len;
                    if (n > best && n <= in.n - i && !memcmp(s + i, piece(m, j), n)) {
                        best = n;
                        id = j;
                    }
                }
            if (!best) {
                i++;
                continue;
            }
            if (!(policy.allow & (UINT64_C(1) << (id - 256)))) {
                if (policy.reject_other)
                    return BPE_SPECIAL;
                i += best;
                continue;
            }
            TRY(ordinary(m, s + start, i - start, visit, ctx));
            TRY(visit(ctx, s + i, best, id));
            i += best;
            start = i;
        }
    }
    return ordinary(m, s + start, in.n - start, visit, ctx);
}

/* Independent records are assigned dynamically. Results keep their input order. */
typedef int (*Job)(void *, size_t);
typedef struct {
    Job fn;
    void *ctx;
    size_t n;
    atomic_size_t next;
    atomic_int error;
} Queue;
static void *worker(void *arg) {
    Queue *q = arg;
    while (!atomic_load(&q->error)) {
        size_t i = atomic_fetch_add(&q->next, 1);
        if (i >= q->n)
            break;
        int e = q->fn(q->ctx, i);
        if (e)
            atomic_store(&q->error, e);
    }
    return NULL;
}
static int parallel(unsigned threads, size_t n, Job fn, void *ctx) {
    if (!threads || threads > 256)
        return BPE_ARGUMENT;
    if (threads > n)
        threads = (unsigned)n;
    if (threads <= 1) {
        for (size_t i = 0; i < n; i++)
            TRY(fn(ctx, i));
        return 0;
    }
    Queue q = {fn, ctx, n, 0, 0};
    pthread_t workers[255];
    unsigned started = 0;
    for (; started < threads - 1; started++) {
        if (pthread_create(&workers[started], NULL, worker, &q)) {
            atomic_store(&q.error, BPE_THREAD);
            break;
        }
    }
    worker(&q);
    for (unsigned i = 0; i < started; i++)
        pthread_join(workers[i], NULL);
    return atomic_load(&q.error);
}

/* Training. A word's first appearance determines its position in tie breaks.
 * Slot zero is reserved for null links. Weights include identical later words. */
typedef struct {
    const Byte *s;
    size_t n;
    uint64_t hash;
} Span;
typedef struct {
    Span span;
    uint64_t weight;
} Word;
typedef struct {
    Id token, prev, next, before, after;
    uint64_t weight;
} Node;
typedef struct {
    uint64_t key, count;
    Id head, first, pos;
    int dirty;
} Pair;
typedef struct {
    Map words, index;
    BpeBuffer unique, nodes, pairs, heap, touched, occurrences;
    size_t symbols;
} Trainer;
static int span_visit(void *ctx, const Byte *s, size_t n, Id id) {
    if (id)
        return 0; /* A recognized control marker is a hard boundary. */
    Span span = {s, n, span_hash(s, n)};
    PUSH((BpeBuffer *)ctx, Span, span);
    return 0;
}
typedef struct {
    const Bpe *m;
    const BpeInput *in;
    BpePolicy policy;
    BpeBuffer *spans;
} SplitJob;
static int split_job(void *arg, size_t i) {
    SplitJob *j = arg;
    return scan(j->m, j->in[i], j->policy, span_visit, &j->spans[i]);
}
static int intern(Trainer *t, Span s) {
    TRY(grow(&t->words));
    uint64_t h = s.hash;
    for (;; h++) {
        Slot *p = lookup(&t->words, h);
        if (!p->value) {
            if (s.n > UINT32_MAX - 1 - t->symbols)
                return BPE_LIMIT;
            Word word = {s, 1};
            PUSH(&t->unique, Word, word);
            *p = (Slot){h, (Id)t->unique.n};
            t->words.n++;
            t->symbols += s.n;
            return 0;
        }
        Word *w = (Word *)t->unique.data + p->value - 1;
        if (w->span.n == s.n && !memcmp(w->span.s, s.s, s.n)) {
            w->weight++;
            return 0;
        }
    }
}
static int collect(Trainer *t, Bpe *m, const BpeInput *in, size_t n, BpePolicy policy,
                   unsigned threads) {
    /* Bound temporary span storage independently of the record count. */
    BpeBuffer spans[1024] = {0};
    int e = 0;
    for (size_t start = 0; start < n && !e;) {
        size_t k = n - start < 1024 ? n - start : 1024;
        SplitJob job = {m, in + start, policy, spans};
        e = parallel(threads, k, split_job, &job);
        for (size_t i = 0; i < k && !e; i++) {
            for (size_t j = 0; j < spans[i].n && !e; j++)
                e = intern(t, ((Span *)spans[i].data)[j]);
            spans[i].n = 0;
        }
        start += k;
    }
    for (size_t i = 0; i < 1024; i++)
        bpe_release(&spans[i]);
    free(t->words.slots);
    t->words = (Map){0};
    return e;
}
#define PAIRS(t) ((Pair *)(t)->pairs.data)
#define NODES(t) ((Node *)(t)->nodes.data)
#define HEAP(t) ((Id *)(t)->heap.data)
static int better(Trainer *t, Id a, Id b) {
    Pair *p = PAIRS(t);
    return p[a].count != p[b].count ? p[a].count > p[b].count : p[a].first < p[b].first;
}
static void place(Trainer *t, Id i, Id a) {
    HEAP(t)[i] = a;
    PAIRS(t)[a].pos = i;
}
static void fix_heap(Trainer *t, Id i, Id a) {
    Id *h = HEAP(t);
    while (i > 1 && better(t, a, h[i / 2])) {
        place(t, i, h[i / 2]);
        i /= 2;
    }
    while ((size_t)i * 2 < t->heap.n) {
        Id child = i * 2;
        if (child + 1 < t->heap.n && better(t, h[child + 1], h[child]))
            child++;
        if (!better(t, h[child], a))
            break;
        place(t, i, h[child]);
        i = child;
    }
    place(t, i, a);
}
/* Remove a changed pair from the indexed heap once per merge. Reinsert it
 * only when all local updates have completed. */
static int touch(Trainer *t, Id a) {
    Pair *p = PAIRS(t) + a;
    if (p->dirty)
        return 0;
    PUSH(&t->touched, Id, a);
    p->dirty = 1;
    if (p->pos) {
        Id i = p->pos;
        p->pos = 0;
        t->heap.n--;
        if (i < t->heap.n)
            fix_heap(t, i, HEAP(t)[t->heap.n]);
    }
    return 0;
}
static int flush_pairs(Trainer *t) {
    for (size_t i = 0; i < t->touched.n; i++) {
        Id a = ((Id *)t->touched.data)[i];
        Pair *p = PAIRS(t) + a;
        p->dirty = 0;
        if (!p->count)
            continue;
        if (!p->first) {
            Id first = UINT32_MAX;
            for (Id x = p->head; x; x = NODES(t)[x].after)
                if (x < first)
                    first = x;
            p->first = first;
        }
        PUSH(&t->heap, Id, a);
        fix_heap(t, (Id)t->heap.n - 1, a);
    }
    t->touched.n = 0;
    return 0;
}
/* Each live adjacency belongs to one pair's intrusive occurrence list. */
static int edge(Trainer *t, Id x, int add) {
    Node *v = NODES(t);
    if (!x || !v[x].next)
        return 0;
    uint64_t key = pairkey(v[x].token, v[v[x].next].token);
    if (add)
        TRY(grow(&t->index));
    Slot *s = lookup(&t->index, key);
    if (!s->value) {
        if (!add)
            return BPE_FORMAT;
        if (t->pairs.n >= UINT32_MAX)
            return BPE_LIMIT;
        Pair fresh = {.key = key};
        PUSH(&t->pairs, Pair, fresh);
        *s = (Slot){key, (Id)t->pairs.n - 1};
        t->index.n++;
    }
    TRY(touch(t, s->value));
    Pair *p = PAIRS(t) + s->value;
    if (add) {
        if (UINT64_MAX - p->count < v[x].weight)
            return BPE_LIMIT;
        p->count += v[x].weight;
        v[x].before = 0;
        v[x].after = p->head;
        if (p->head)
            v[p->head].before = x;
        if (!p->head || (p->first && x < p->first))
            p->first = x;
        p->head = x;
    } else {
        p->count -= v[x].weight;
        if (v[x].before)
            v[v[x].before].after = v[x].after;
        else
            p->head = v[x].after;
        if (v[x].after)
            v[v[x].after].before = v[x].before;
        if (p->first == x)
            p->first = 0;
    }
    return 0;
}
static int init_pairs(Trainer *t) {
    TRY(reserve(&t->nodes, t->symbols + 1, sizeof(Node)));
    t->nodes.n = 1;
    PUSH(&t->pairs, Pair, ((Pair){0}));
    PUSH(&t->heap, Id, 0);
    for (size_t i = 0; i < t->unique.n; i++) {
        Word w = ((Word *)t->unique.data)[i];
        for (size_t j = 0; j < w.span.n; j++) {
            Id x = (Id)t->nodes.n++;
            NODES(t)
            [x] = (Node){w.span.s[j], j ? x - 1 : 0, j + 1 < w.span.n ? x + 1 : 0, 0, 0, w.weight};
            if (j)
                TRY(edge(t, x - 1, 1));
        }
    }
    bpe_release(&t->unique);
    return flush_pairs(t);
}
static int cmp_id(const void *a, const void *b) {
    Id x = *(const Id *)a, y = *(const Id *)b;
    return (x > y) - (x < y);
}
static int learn(Trainer *t, Bpe *m, uint64_t minimum) {
    TRY(init_pairs(t));
    Node *v = NODES(t);
    while (m->n < m->limit && t->heap.n > 1) {
        Pair winner = PAIRS(t)[HEAP(t)[1]];
        if (winner.count < minimum)
            break;
        Id a = (Id)(winner.key >> 32), b = (Id)winner.key, new_id = m->n;
        TRY(add_rule(m, a, b));
        t->occurrences.n = 0;
        for (Id x = winner.head; x; x = v[x].after)
            PUSH(&t->occurrences, Id, x);
        /* Only pairs of equal symbols can overlap. */
        if (a == b)
            qsort(t->occurrences.data, t->occurrences.n, sizeof(Id), cmp_id);
        for (size_t i = 0; i < t->occurrences.n; i++) {
            Id x = ((Id *)t->occurrences.data)[i], y = v[x].next;
            if (!y || v[x].token != a || v[y].token != b)
                continue;
            Id prev = v[x].prev, next = v[y].next;
            TRY(edge(t, prev, 0));
            TRY(edge(t, x, 0));
            TRY(edge(t, y, 0));
            v[x].token = new_id;
            v[x].next = next;
            v[y].next = 0;
            if (next)
                v[next].prev = x;
            TRY(edge(t, prev, 1));
            TRY(edge(t, x, 1));
        }
        TRY(flush_pairs(t));
    }
    return 0;
}
int bpe_train(Bpe **out, const BpeConfig *cfg, const BpeInput *in, size_t n, unsigned threads) {
    if (!out || !cfg || (!in && n) || !threads || threads > 256 || !cfg->min_freq ||
        (cfg->nspecial && !cfg->special))
        return BPE_ARGUMENT;
    *out = NULL;
    Bpe *m = NULL;
    Trainer t = {0};
    int e = setup(&m, cfg->vocab, cfg->nspecial, cfg->spanish);
    for (Id i = 0; !e && i < cfg->nspecial; i++) {
        const char *s = cfg->special[i];
        e = s && *s ? add_literal(m, (const Byte *)s, strlen(s)) : BPE_ARGUMENT;
    }
    if (!e)
        e = collect(&t, m, in, n, cfg->policy, threads);
    if (!e && m->n < m->limit)
        e = learn(&t, m, cfg->min_freq);
    free(t.index.slots);
    bpe_release(&t.unique);
    bpe_release(&t.nodes);
    bpe_release(&t.pairs);
    bpe_release(&t.heap);
    bpe_release(&t.touched);
    bpe_release(&t.occurrences);
    if (e)
        bpe_free(m);
    else
        *out = m;
    return e;
}

/* Encode by rank, then leftmost position. Small spans use a compact array.
 * For long spans stale heap entries are discarded when popped. */
typedef struct {
    Id rank, index;
} Candidate;
typedef struct {
    Id prev, next;
} Link;
typedef struct {
    Bpe *m;
    BpeBuffer *out, links, candidates;
} Encoder;
static Id rank_of(Bpe *m, Id a, Id b) {
    if ((a | b) < 256)
        return m->byte_rank[256 * a + b];
    return lookup(&m->ranks, pairkey(a, b))->value;
}
static int earlier(Candidate a, Candidate b) {
    return a.rank != b.rank ? a.rank < b.rank : a.index < b.index;
}
static int offer(Encoder *e, Id *ids, Id i) {
    Link *l = e->links.data;
    if (i == UINT32_MAX || l[i].next == UINT32_MAX)
        return 0;
    Id rank = rank_of(e->m, ids[i], ids[l[i].next]);
    if (!rank)
        return 0;
    BpeBuffer *buf = &e->candidates;
    TRY(reserve(buf, buf->n + 1, sizeof(Candidate)));
    Candidate c = {rank, i}, *h = buf->data;
    size_t pos = buf->n++;
    while (pos && earlier(c, h[(pos - 1) / 2])) {
        h[pos] = h[(pos - 1) / 2];
        pos = (pos - 1) / 2;
    }
    h[pos] = c;
    return 0;
}
static int encode_long(Encoder *e, Id *ids, Id n) {
    TRY(reserve(&e->links, n, sizeof(Link)));
    Link *l = e->links.data;
    BpeBuffer *buf = &e->candidates;
    buf->n = 0;
    for (Id i = 0; i < n; i++) {
        l[i] = (Link){i - 1, i + 1 < n ? i + 1 : UINT32_MAX};
        TRY(offer(e, ids, i));
    }
    while (buf->n) {
        Candidate *h = buf->data, best = h[0], last = h[--buf->n];
        size_t pos = 0;
        while (2 * pos + 1 < buf->n) {
            size_t child = 2 * pos + 1;
            if (child + 1 < buf->n && earlier(h[child + 1], h[child]))
                child++;
            if (!earlier(h[child], last))
                break;
            h[pos] = h[child];
            pos = child;
        }
        h[pos] = last;
        Id i = best.index, j = l[i].next;
        if (j == UINT32_MAX || rank_of(e->m, ids[i], ids[j]) != best.rank)
            continue;
        ids[i] = best.rank;
        l[i].next = l[j].next;
        if (l[j].next != UINT32_MAX)
            l[l[j].next].prev = i;
        l[j].next = UINT32_MAX;
        TRY(offer(e, ids, l[i].prev));
        TRY(offer(e, ids, i));
    }
    size_t used = 0;
    for (Id i = 0; i != UINT32_MAX; i = l[i].next)
        ids[used++] = ids[i];
    e->out->n += used;
    return 0;
}
static int encode_span(void *ctx, const Byte *s, size_t n, Id id) {
    Encoder *e = ctx;
    BpeBuffer *o = e->out;
    if (id) {
        PUSH(o, Id, id);
        return 0;
    }
    if (n > UINT32_MAX || n > SIZE_MAX - o->n)
        return BPE_LIMIT;
    if (n > 2 && n <= MAX_PIECE && e->m->whole.n) {
        Id hit = lookup(&e->m->whole, span_hash(s, n))->value;
        if (hit && e->m->tokens[hit].len == n && !memcmp(s, piece(e->m, hit), n)) {
            PUSH(o, Id, hit);
            return 0;
        }
    }
    TRY(reserve(o, o->n + n, sizeof(Id)));
    Id *ids = (Id *)o->data + o->n;
    for (size_t i = 0; i < n; i++)
        ids[i] = s[i];
    if (n > 48)
        return encode_long(e, ids, (Id)n);
    while (n > 1) {
        Id best = UINT32_MAX;
        size_t pos = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            Id r = rank_of(e->m, ids[i], ids[i + 1]);
            if (r && r < best) {
                best = r;
                pos = i;
            }
        }
        if (best == UINT32_MAX)
            break;
        ids[pos] = best;
        memmove(ids + pos + 1, ids + pos + 2, (n - pos - 2) * sizeof(Id));
        n--;
    }
    o->n += n;
    return 0;
}
int bpe_encode(Bpe *m, BpeInput in, BpePolicy policy, BpeBuffer *out) {
    if (!m || !out)
        return BPE_ARGUMENT;
    Encoder e = {.m = m, .out = out};
    out->n = 0;
    int err = scan(m, in, policy, encode_span, &e);
    bpe_release(&e.links);
    bpe_release(&e.candidates);
    if (err)
        out->n = 0;
    return err;
}
int bpe_decode(const Bpe *m, BpeInput in, int skip, BpeBuffer *out) {
    if (!m || !out || (!in.data && in.n))
        return BPE_ARGUMENT;
    const Id *ids = in.data;
    size_t n = 0;
    out->n = 0;
    for (size_t i = 0; i < in.n; i++) {
        Id id = ids[i];
        if (id >= m->n)
            return BPE_ID;
        if (skip && special(m, id))
            continue;
        size_t len = m->tokens[id].len;
        if (n > SIZE_MAX - len)
            return BPE_LIMIT;
        n += len;
    }
    TRY(reserve(out, n, 1));
    for (size_t i = 0; i < in.n; i++) {
        Id id = ids[i];
        if (skip && special(m, id))
            continue;
        Id len = m->tokens[id].len;
        memcpy((Byte *)out->data + out->n, piece(m, id), len);
        out->n += len;
    }
    return 0;
}
typedef struct {
    Bpe *m;
    const BpeInput *in;
    BpeBuffer *out;
    BpePolicy policy;
    int decode, skip;
} Batch;
static int batch_job(void *arg, size_t i) {
    Batch *b = arg;
    return b->decode ? bpe_decode(b->m, b->in[i], b->skip, &b->out[i])
                     : bpe_encode(b->m, b->in[i], b->policy, &b->out[i]);
}
int bpe_batch(Bpe *m, const BpeInput *in, BpeBuffer *out, size_t n, unsigned threads, int decode,
              int skip, BpePolicy policy) {
    if (!m || (!in && n) || (!out && n))
        return BPE_ARGUMENT;
    Batch b = {m, in, out, policy, decode, skip};
    int e = parallel(threads, n, batch_job, &b);
    if (e)
        for (size_t i = 0; i < n; i++)
            out[i].n = 0;
    return e;
}

/* Model v1. All integers little endian. FNV-1a detects accidental corruption. */
static void pack32(Byte *p, Id x) {
    for (unsigned i = 0; i < 4; i++)
        p[i] = (Byte)(x >> (8 * i));
}
static Id unpack32(const Byte *p) {
    return (Id)p[0] | (Id)p[1] << 8 | (Id)p[2] << 16 | (Id)p[3] << 24;
}
typedef struct {
    FILE *file;
    Id check;
    int read;
} Stream;
static int transfer(Stream *s, Byte *data, size_t n) {
    if (s->read) {
        if (fread(data, 1, n, s->file) != n)
            return BPE_FORMAT;
    } else if (fwrite(data, 1, n, s->file) != n)
        return BPE_IO;
    for (size_t i = 0; i < n; i++)
        s->check = (s->check ^ data[i]) * 16777619u;
    return 0;
}
static int integer(Stream *s, Id *x) {
    Byte p[4];
    if (!s->read)
        pack32(p, *x);
    TRY(transfer(s, p, 4));
    if (s->read)
        *x = unpack32(p);
    return 0;
}
static int model_io(Bpe **ptr, Stream *s) {
    Bpe *m = *ptr;
    Id header[] = {0x45504243, 1, 1500, m ? m->n : 0, m ? m->ns : 0, m ? (Id)m->spanish : 0};
    for (size_t i = 0; i < 6; i++)
        TRY(integer(s, &header[i]));
    if (header[0] != 0x45504243 || header[1] != 1 || header[2] != 1500 || header[5] > 1)
        return BPE_FORMAT;
    if (s->read) {
        TRY(setup(ptr, header[3], header[4], (int)header[5]));
        m = *ptr;
    }
    for (Id i = 256; i < 256 + m->ns; i++) {
        Id n = s->read ? 0 : m->tokens[i].len;
        TRY(integer(s, &n));
        if (!n || n > MAX_PIECE)
            return BPE_FORMAT;
        if (s->read) {
            Byte *buf = malloc(n);
            if (!buf)
                return BPE_MEMORY;
            int err = transfer(s, buf, n);
            if (!err)
                err = memchr(buf, 0, n) ? BPE_FORMAT : add_literal(m, buf, n);
            free(buf);
            if (err)
                return err;
        } else
            TRY(transfer(s, (Byte *)piece(m, i), n));
    }
    for (Id i = 256 + m->ns; i < header[3]; i++) {
        Id a = s->read ? 0 : m->tokens[i].left, b = s->read ? 0 : m->tokens[i].right;
        TRY(integer(s, &a));
        TRY(integer(s, &b));
        if (s->read)
            TRY(add_rule(m, a, b));
    }
    Id expected = s->check, check = expected;
    TRY(integer(s, &check));
    if (check != expected || (s->read && (fgetc(s->file) != EOF || ferror(s->file))))
        return BPE_FORMAT;
    return 0;
}
int bpe_save(Bpe *m, const char *path) {
    if (!m || !path || !*path)
        return BPE_ARGUMENT;
    size_t n = strlen(path);
    char *tmp = malloc(n + 8);
    if (!tmp)
        return BPE_MEMORY;
    memcpy(tmp, path, n);
    memcpy(tmp + n, ".XXXXXX", 8);
    int fd = mkstemp(tmp);
    if (fd < 0) {
        free(tmp);
        return BPE_IO;
    }
    FILE *f = fdopen(fd, "wb");
    int e = BPE_IO;
    if (f) {
        Stream s = {f, 2166136261u, 0};
        e = model_io(&m, &s);
        if (fclose(f))
            e = BPE_IO;
        if (!e && rename(tmp, path))
            e = BPE_IO;
    } else
        close(fd);
    if (e)
        unlink(tmp);
    free(tmp);
    return e;
}
int bpe_load(Bpe **out, const char *path) {
    if (!out || !path)
        return BPE_ARGUMENT;
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f)
        return BPE_IO;
    Stream s = {f, 2166136261u, 1};
    Bpe *m = NULL;
    int e = model_io(&m, &s);
    fclose(f);
    if (e)
        bpe_free(m);
    else
        *out = m;
    return e;
}

#ifndef BPE_NO_MAIN
static void usage(void) {
    fputs("Usage: bpe COMMAND MODEL [OPTIONS] [INPUT|-]\n"
          "  train    --vocab N --min-freq N --threads N --lines --raw\n"
          "           --no-specials | --special STRING (repeat to replace defaults)\n"
          "  encode   --text (otherwise little-endian uint32)\n"
          "  decode   --text --skip-special\n"
          "  inspect  --merges\n"
          "Train and encode accept --allow ID (repeat), --allow-all or --strict.\n"
          "Without a policy, marker spellings are ordinary bytes.\n",
          stderr);
}
static int read_all(FILE *f, BpeBuffer *b) {
    for (;;) {
        if (b->n > SIZE_MAX - 65536)
            return BPE_LIMIT;
        TRY(reserve(b, b->n + 65536, 1));
        size_t n = fread((Byte *)b->data + b->n, 1, 65536, f);
        b->n += n;
        if (n < 65536)
            return ferror(f) ? BPE_IO : 0;
    }
}
static int number(const char *s, Id *out) {
    if (!s || *s < '0' || *s > '9')
        return BPE_ARGUMENT;
    errno = 0;
    char *end;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || *end || v > UINT32_MAX)
        return BPE_ARGUMENT;
    *out = (Id)v;
    return 0;
}
static int parse_ids(BpeBuffer *input, int text, BpeBuffer *out) {
    Byte *s = input->data;
    if (!text) {
        if (input->n % 4)
            return BPE_ARGUMENT;
        TRY(reserve(out, input->n / 4, sizeof(Id)));
        for (size_t i = 0; i < input->n; i += 4)
            ((Id *)out->data)[out->n++] = unpack32(s + i);
        return 0;
    }
    for (size_t i = 0; i < input->n;) {
        if (s[i] == ' ' || (s[i] >= 9 && s[i] <= 13)) {
            i++;
            continue;
        }
        if (s[i] < '0' || s[i] > '9')
            return BPE_ARGUMENT;
        uint64_t id = 0;
        do {
            id = id * 10 + s[i++] - '0';
            if (id > UINT32_MAX)
                return BPE_ID;
        } while (i < input->n && s[i] >= '0' && s[i] <= '9');
        PUSH(out, Id, (Id)id);
    }
    return 0;
}
static int run_cli(int argc, char **argv) {
    if (argc < 3)
        return BPE_ARGUMENT;
    int train = !strcmp(argv[1], "train"), encode = !strcmp(argv[1], "encode"),
        decode = !strcmp(argv[1], "decode"), inspect = !strcmp(argv[1], "inspect");
    if (!train && !encode && !decode && !inspect)
        return BPE_ARGUMENT;
    const char *path = argv[2], *input = NULL, *markers[64] = {"<|bos|>", "<|eos|>", "<|pad|>"};
    BpeConfig cfg = {4096, 3, markers, 2, 1, {0, 0}};
    Id threads = 1;
    int lines = 0, text = 0, skip = 0, merges = 0, custom = 0;
    for (int i = 3; i < argc; i++) {
        const char *arg = argv[i];
#define OPT(name) (!strcmp(arg, name))
        if (train && OPT("--raw"))
            cfg.spanish = 0;
        else if (train && OPT("--lines"))
            lines = 1;
        else if (train && OPT("--no-specials") && !custom) {
            cfg.nspecial = 0;
            custom = -1;
        } else if (train && OPT("--special") && custom >= 0 && i + 1 < argc) {
            if (!custom) {
                cfg.nspecial = 0;
                custom = 1;
            }
            if (cfg.nspecial == 64)
                return BPE_LIMIT;
            markers[cfg.nspecial++] = argv[++i];
        } else if (train && OPT("--threads") && i + 1 < argc) {
            TRY(number(argv[++i], &threads));
        } else if (train && OPT("--vocab") && i + 1 < argc) {
            TRY(number(argv[++i], &cfg.vocab));
        } else if (train && OPT("--min-freq") && i + 1 < argc) {
            Id v;
            TRY(number(argv[++i], &v));
            cfg.min_freq = v;
        } else if ((train || encode) && OPT("--strict"))
            cfg.policy.reject_other = 1;
        else if ((train || encode) && OPT("--allow-all"))
            cfg.policy.allow = UINT64_MAX;
        else if ((train || encode) && OPT("--allow") && i + 1 < argc) {
            Id v;
            TRY(number(argv[++i], &v));
            if (v < 256 || v >= 320)
                return BPE_ARGUMENT;
            cfg.policy.allow |= UINT64_C(1) << (v - 256);
        } else if ((encode || decode) && OPT("--text"))
            text = 1;
        else if (decode && OPT("--skip-special"))
            skip = 1;
        else if (inspect && OPT("--merges"))
            merges = 1;
        else if (!inspect && !input && (arg[0] != '-' || OPT("-")))
            input = arg;
        else
            return BPE_ARGUMENT;
#undef OPT
    }
    BpeBuffer data = {0}, out = {0}, ids = {0}, records = {0};
    Bpe *m = NULL;
    int e = 0;
    if (!train)
        e = bpe_load(&m, path);
    if (!e && !inspect) {
        FILE *f = !input || !strcmp(input, "-") ? stdin : fopen(input, "rb");
        if (!f)
            e = BPE_IO;
        else {
            e = read_all(f, &data);
            if (f != stdin)
                fclose(f);
        }
    }
    BpeInput in = {data.data, data.n};
    if (!e && train) {
        if (lines) {
            size_t start = 0;
            Byte *s = data.data;
            for (size_t i = 0; i < data.n; i++) {
                if (s[i] != '\n' && i + 1 < data.n)
                    continue;
                e = reserve(&records, records.n + 1, sizeof(BpeInput));
                if (e)
                    break;
                ((BpeInput *)records.data)[records.n++] =
                    (BpeInput){s + start, i - start + (s[i] != '\n')};
                start = i + 1;
            }
        }
        if (!e)
            e = bpe_train(&m, &cfg, lines ? records.data : &in, lines ? records.n : 1, threads);
        if (!e)
            e = bpe_save(m, path);
        if (!e)
            fprintf(stderr, "vocab=%u merges=%u specials=%u\n", m->n, m->n - 256 - m->ns, m->ns);
    } else if (!e && inspect) {
        printf("vocab=%u merges=%u specials=%u split=%s unicode=15.0\n", m->n, m->n - 256 - m->ns,
               m->ns, m->spanish ? "spanish" : "raw");
        for (Id i = 256; i < 256 + m->ns; i++)
            printf("%u %.*s\n", i, (int)m->tokens[i].len, piece(m, i));
        if (merges)
            for (Id i = 256 + m->ns; i < m->n; i++)
                printf("%u %u %u\n", i, m->tokens[i].left, m->tokens[i].right);
    } else if (!e && encode) {
        e = bpe_encode(m, in, cfg.policy, &out);
        for (size_t i = 0; !e && i < out.n; i++) {
            Id id = ((Id *)out.data)[i];
            if (text)
                printf("%s%u", i ? " " : "", id);
            else {
                Byte p[4];
                pack32(p, id);
                if (fwrite(p, 1, 4, stdout) != 4)
                    e = BPE_IO;
            }
        }
        if (!e && text)
            putchar('\n');
    } else if (!e && decode) {
        e = parse_ids(&data, text, &ids);
        if (!e)
            e = bpe_decode(m, (BpeInput){ids.data, ids.n}, skip, &out);
        if (!e && out.n && fwrite(out.data, 1, out.n, stdout) != out.n)
            e = BPE_IO;
    }
    bpe_release(&records);
    bpe_release(&data);
    bpe_release(&out);
    bpe_release(&ids);
    bpe_free(m);
    if (!e && (fflush(stdout) || ferror(stdout)))
        e = BPE_IO;
    return e;
}
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        usage();
        return 0;
    }
    int e = run_cli(argc, argv);
    if (e) {
        fprintf(stderr, "bpe: %s\n", bpe_error(e));
        if (e == BPE_ARGUMENT)
            usage();
    }
    return e ? 1 : 0;
}
#endif

/* Unicode 15.0 transitions, encoded as (first code point << 3) | class.
 * Generated with Python unicodedata.category (L/M/N/Z and U+0085). */
static unsigned category(unsigned cp) {
    static const unsigned transitions[] = {
        1024,    1068,    1072,    1284,    1288,    1361,    1368,    1427,    1440,    1449,
        1456,    1483,    1489,    1496,    1507,    1528,    1537,    1720,    1729,    1976,
        1985,    5648,    5681,    5776,    5889,    5928,    5985,    5992,    6001,    6008,
        6146,    7041,    7080,    7089,    7104,    7121,    7152,    7161,    7168,    7217,
        7224,    7233,    7256,    7265,    7272,    7281,    7440,    7449,    8112,    8121,
        9232,    9242,    9297,    10624,   10633,   10936,   10953,   10960,   11009,   11336,
        11402,   11760,   11770,   11776,   11786,   11800,   11810,   11824,   11834,   11840,
        11905,   12120,   12153,   12184,   12418,   12504,   12545,   12890,   13059,   13136,
        13169,   13186,   13193,   13984,   13993,   14002,   14056,   14074,   14121,   14138,
        14152,   14162,   14193,   14211,   14289,   14312,   14329,   14336,   14465,   14474,
        14481,   14722,   14936,   14953,   15666,   15753,   15760,   15875,   15953,   16218,
        16289,   16304,   16337,   16344,   16362,   16368,   16385,   16562,   16593,   16602,
        16673,   16682,   16705,   16714,   16752,   16897,   17098,   17120,   17153,   17240,
        17281,   17472,   17481,   17528,   17602,   17665,   18002,   18192,   18202,   18465,
        18898,   18921,   18930,   19073,   19082,   19137,   19218,   19232,   19251,   19328,
        19337,   19466,   19488,   19497,   19560,   19577,   19592,   19609,   19784,   19793,
        19848,   19857,   19864,   19889,   19920,   19938,   19945,   19954,   20008,   20026,
        20040,   20058,   20081,   20088,   20154,   20160,   20193,   20208,   20217,   20242,
        20256,   20275,   20353,   20368,   20387,   20432,   20449,   20456,   20466,   20472,
        20490,   20512,   20521,   20568,   20601,   20616,   20633,   20808,   20817,   20872,
        20881,   20896,   20905,   20920,   20929,   20944,   20962,   20968,   20978,   21016,
        21050,   21064,   21082,   21104,   21130,   21136,   21193,   21224,   21233,   21240,
        21299,   21378,   21393,   21418,   21424,   21514,   21536,   21545,   21616,   21625,
        21648,   21657,   21832,   21841,   21896,   21905,   21920,   21929,   21968,   21986,
        21993,   22002,   22064,   22074,   22096,   22106,   22128,   22145,   22152,   22273,
        22290,   22304,   22323,   22400,   22473,   22482,   22528,   22538,   22560,   22569,
        22632,   22649,   22664,   22681,   22856,   22865,   22920,   22929,   22944,   22953,
        22992,   23010,   23017,   23026,   23080,   23098,   23112,   23130,   23152,   23210,
        23232,   23265,   23280,   23289,   23314,   23328,   23347,   23424,   23433,   23443,
        23488,   23570,   23577,   23584,   23593,   23640,   23665,   23688,   23697,   23728,
        23753,   23768,   23777,   23784,   23793,   23808,   23833,   23848,   23873,   23896,
        23921,   24016,   24050,   24088,   24114,   24136,   24146,   24176,   24193,   24200,
        24250,   24256,   24371,   24472,   24578,   24617,   24680,   24689,   24712,   24721,
        24904,   24913,   25040,   25058,   25065,   25074,   25128,   25138,   25160,   25170,
        25200,   25258,   25272,   25281,   25304,   25321,   25328,   25345,   25362,   25376,
        25395,   25472,   25539,   25592,   25601,   25610,   25632,   25641,   25704,   25713,
        25736,   25745,   25928,   25937,   26016,   26025,   26064,   26082,   26089,   26098,
        26152,   26162,   26184,   26194,   26224,   26282,   26296,   26345,   26360,   26369,
        26386,   26400,   26419,   26496,   26505,   26522,   26528,   26626,   26657,   26728,
        26737,   26760,   26769,   27098,   27113,   27122,   27176,   27186,   27208,   27218,
        27249,   27256,   27297,   27322,   27331,   27385,   27410,   27424,   27443,   27592,
        27601,   27648,   27658,   27680,   27689,   27832,   27857,   28048,   28057,   28128,
        28137,   28144,   28161,   28216,   28242,   28248,   28282,   28328,   28338,   28344,
        28354,   28416,   28467,   28544,   28562,   28576,   28681,   29066,   29073,   29090,
        29144,   29185,   29242,   29304,   29315,   29392,   29705,   29720,   29729,   29736,
        29745,   29784,   29793,   29984,   29993,   30000,   30009,   30090,   30097,   30114,
        30185,   30192,   30209,   30248,   30257,   30264,   30274,   30328,   30339,   30416,
        30433,   30464,   30721,   30728,   30914,   30928,   30979,   31136,   31146,   31152,
        31162,   31168,   31178,   31184,   31218,   31233,   31296,   31305,   31592,   31626,
        31784,   31794,   31809,   31850,   31936,   31946,   32232,   32306,   32312,   32769,
        33114,   33273,   33283,   33360,   33409,   33458,   33489,   33522,   33545,   33554,
        33577,   33594,   33649,   33674,   33705,   33810,   33905,   33914,   33923,   34002,
        34032,   34049,   34352,   34361,   34368,   34409,   34416,   34433,   34776,   34785,
        37448,   37457,   37488,   37505,   37560,   37569,   37576,   37585,   37616,   37633,
        37960,   37969,   38000,   38017,   38280,   38289,   38320,   38337,   38392,   38401,
        38408,   38417,   38448,   38465,   38584,   38593,   39048,   39057,   39088,   39105,
        39640,   39658,   39680,   39755,   39912,   39937,   40064,   40193,   40880,   40897,
        40944,   40969,   45928,   45945,   46084,   46089,   46296,   46337,   46936,   46963,
        46985,   47048,   47105,   47250,   47280,   47353,   47506,   47528,   47617,   47762,
        47776,   47873,   47976,   47985,   48008,   48018,   48032,   48129,   48546,   48800,
        48825,   48832,   48865,   48874,   48880,   48899,   48976,   49027,   49104,   49242,
        49264,   49274,   49283,   49360,   49409,   50120,   50177,   50218,   50233,   50506,
        50513,   50520,   50561,   51120,   51201,   51448,   51458,   51552,   51586,   51680,
        51763,   51841,   52080,   52097,   52136,   52225,   52576,   52609,   52816,   52867,
        52952,   53249,   53434,   53472,   53505,   53930,   54008,   54018,   54248,   54266,
        54275,   54352,   54403,   54480,   54585,   54592,   54658,   54904,   55298,   55337,
        55714,   55849,   55912,   55939,   56016,   56154,   56224,   56322,   56345,   56586,
        56689,   56707,   56785,   57138,   57248,   57345,   57634,   57792,   57859,   57936,
        57961,   57987,   58065,   58352,   58369,   58440,   58497,   58840,   58857,   58880,
        59010,   59032,   59042,   59209,   59242,   59249,   59298,   59305,   59322,   59345,
        59352,   59393,   60930,   61441,   63664,   63681,   63728,   63745,   64048,   64065,
        64112,   64129,   64192,   64201,   64208,   64217,   64224,   64233,   64240,   64249,
        64496,   64513,   64936,   64945,   65000,   65009,   65016,   65041,   65064,   65073,
        65128,   65153,   65184,   65201,   65248,   65281,   65384,   65425,   65448,   65457,
        65512,   65540,   65624,   65860,   65872,   65916,   65920,   66300,   66304,   66435,
        66441,   66448,   66467,   66512,   66553,   66563,   66640,   66689,   66792,   67202,
        67464,   67601,   67608,   67641,   67648,   67665,   67744,   67753,   67760,   67785,
        67824,   67873,   67880,   67889,   67896,   67905,   67912,   67921,   67952,   67961,
        68048,   68065,   68096,   68137,   68176,   68209,   68216,   68227,   68633,   68651,
        68688,   74499,   74976,   75603,   75776,   80819,   81056,   90113,   91944,   91993,
        92026,   92049,   92064,   92139,   92144,   92161,   92464,   92473,   92480,   92521,
        92528,   92545,   92992,   93049,   93056,   93178,   93185,   93368,   93441,   93496,
        93505,   93560,   93569,   93624,   93633,   93688,   93697,   93752,   93761,   93816,
        93825,   93880,   93889,   93944,   93954,   94208,   94585,   94592,   98308,   98312,
        98345,   98363,   98368,   98571,   98642,   98688,   98697,   98736,   98755,   98777,
        98792,   98825,   99512,   99530,   99544,   99561,   99584,   99593,   100312,  100321,
        100352,  100393,  100736,  100745,  101496,  101523,  101552,  101633,  101888,  102273,
        102400,  102659,  102736,  102979,  103040,  103051,  103168,  103427,  103504,  103819,
        103936,  106497,  159232,  159745,  337000,  337537,  337904,  337921,  340072,  340097,
        340227,  340305,  340320,  340481,  340858,  340888,  340898,  340976,  340985,  341234,
        341249,  341811,  341890,  341904,  342201,  342272,  342289,  343112,  343129,  343640,
        343681,  343696,  343705,  343712,  343721,  343760,  343953,  344082,  344089,  344114,
        344121,  344154,  344161,  344346,  344384,  344418,  344424,  344451,  344496,  344577,
        344992,  345090,  345105,  345506,  345648,  345731,  345808,  345858,  346001,  346048,
        346073,  346080,  346089,  346106,  346115,  346193,  346418,  346480,  346497,  346682,
        346784,  346881,  347112,  347138,  347169,  347546,  347656,  347769,  347779,  347856,
        347905,  347946,  347953,  348035,  348113,  348152,  348161,  348490,  348600,  348673,
        348698,  348705,  348770,  348784,  348803,  348880,  348929,  349112,  349137,  349146,
        349169,  349570,  349577,  349586,  349609,  349626,  349641,  349682,  349697,  349706,
        349713,  349720,  349913,  349936,  349953,  350042,  350080,  350097,  350122,  350136,
        350217,  350264,  350281,  350328,  350345,  350392,  350465,  350520,  350529,  350584,
        350593,  350936,  350945,  351056,  351105,  352026,  352088,  352098,  352112,  352131,
        352208,  352257,  441632,  441729,  441912,  441945,  442336,  509953,  512880,  512897,
        513744,  514049,  514104,  514201,  514240,  514281,  514290,  514297,  514376,  514385,
        514488,  514497,  514536,  514545,  514552,  514561,  514576,  514585,  514600,  514609,
        515472,  515737,  518640,  518785,  519296,  519313,  519744,  520065,  520160,  520194,
        520320,  520450,  520576,  521089,  521128,  521137,  522216,  522371,  522448,  522505,
        522712,  522761,  522968,  523057,  523768,  523793,  523840,  523857,  523904,  523921,
        523968,  523985,  524008,  524289,  524384,  524393,  524600,  524609,  524760,  524769,
        524784,  524793,  524912,  524929,  525040,  525313,  526296,  526395,  526752,  526851,
        527304,  527443,  527456,  528362,  528368,  529409,  529640,  529665,  530056,  530178,
        530187,  530400,  530433,  530691,  530720,  530793,  530955,  530961,  531027,  531032,
        531073,  531378,  531416,  531457,  531696,  531713,  532000,  532033,  532096,  532107,
        532144,  532481,  533744,  533763,  533840,  533889,  534176,  534209,  534496,  534529,
        534848,  534913,  535328,  535425,  535512,  535521,  535640,  535649,  535704,  535713,
        535728,  535737,  535824,  535833,  535952,  535961,  536016,  536025,  536040,  536577,
        539064,  539137,  539312,  539393,  539456,  539649,  539696,  539705,  540040,  540049,
        540120,  540673,  540720,  540737,  540744,  540753,  541104,  541113,  541128,  541153,
        541160,  541177,  541360,  541379,  541441,  541624,  541643,  541697,  541944,  542011,
        542080,  542465,  542616,  542625,  542640,  542683,  542721,  542899,  542944,  542977,
        543184,  543745,  544192,  544227,  544241,  544259,  544384,  544403,  544769,  544778,
        544800,  544810,  544824,  544866,  544897,  544928,  544937,  544960,  544969,  545200,
        545218,  545240,  545274,  545283,  545352,  545537,  545771,  545784,  545793,  546027,
        546048,  546305,  546368,  546377,  546602,  546616,  546651,  546688,  546817,  547248,
        547329,  547504,  547523,  547585,  547736,  547779,  547841,  547984,  548171,  548224,
        548865,  549448,  549889,  550296,  550401,  550808,  550867,  550913,  551202,  551232,
        551299,  551376,  553731,  553976,  553985,  554320,  554330,  554344,  554369,  554384,
        554986,  555009,  555243,  555321,  555328,  555393,  555570,  555659,  555688,  555905,
        556050,  556080,  556417,  556587,  556640,  556801,  556984,  557058,  557081,  557506,
        557624,  557715,  557954,  557961,  557978,  557993,  558000,  558074,  558105,  558466,
        558552,  558610,  558616,  558721,  558920,  558979,  559056,  559106,  559129,  559418,
        559528,  559539,  559616,  559649,  559658,  559673,  559680,  559745,  560026,  560032,
        560049,  560056,  560130,  560153,  560538,  560649,  560680,  560714,  560744,  560754,
        560771,  560849,  560856,  560865,  560872,  560907,  561064,  561153,  561296,  561305,
        561506,  561600,  561650,  561657,  561674,  561680,  562177,  562232,  562241,  562248,
        562257,  562288,  562297,  562416,  562425,  562504,  562561,  562938,  563032,  563075,
        563152,  563202,  563232,  563241,  563304,  563321,  563336,  563353,  563528,  563537,
        563592,  563601,  563616,  563625,  563664,  563674,  563689,  563698,  563752,  563770,
        563784,  563802,  563824,  563841,  563848,  563898,  563904,  563945,  563986,  564000,
        564018,  564072,  564098,  564136,  565249,  565674,  565817,  565848,  565891,  565968,
        566002,  566009,  566032,  566273,  566658,  566817,  566832,  566841,  566848,  566915,
        566992,  568321,  568698,  568752,  568770,  568840,  569025,  569058,  569072,  569345,
        569730,  569864,  569889,  569896,  569987,  570064,  570369,  570714,  570817,  570824,
        570883,  570960,  571393,  571608,  571626,  571744,  571779,  571872,  571905,  571960,
        573441,  573794,  573912,  574721,  575235,  575384,  575481,  575544,  575561,  575568,
        575585,  575648,  575657,  575672,  575681,  575874,  575920,  575930,  575944,  575962,
        575993,  576002,  576009,  576018,  576032,  576131,  576208,  576769,  576832,  576849,
        577162,  577216,  577234,  577289,  577296,  577305,  577314,  577320,  577537,  577546,
        577625,  577946,  578001,  578010,  578040,  578106,  578112,  578177,  578186,  578273,
        578642,  578768,  578793,  578800,  578945,  579528,  581633,  581704,  581713,  582010,
        582072,  582082,  582145,  582152,  582275,  582504,  582545,  582784,  582802,  582976,
        582986,  583096,  583681,  583736,  583745,  583760,  583769,  584074,  584120,  584146,
        584152,  584162,  584176,  584186,  584241,  584250,  584256,  584323,  584400,  584449,
        584496,  584505,  584520,  584529,  584786,  584824,  584834,  584848,  584858,  584897,
        584904,  584963,  585040,  587521,  587674,  587704,  587778,  587793,  587802,  587809,
        587912,  587921,  588194,  588248,  588274,  588312,  588419,  588496,  589185,  589192,
        589315,  589480,  589825,  597200,  598019,  598904,  599041,  600608,  621697,  622472,
        622593,  631168,  631298,  631305,  631354,  631472,  663553,  668216,  737281,  741832,
        741889,  742136,  742147,  742224,  742273,  742904,  742915,  742992,  743041,  743280,
        743298,  743336,  743425,  743810,  743864,  743937,  743968,  744067,  744144,  744155,
        744208,  744217,  744384,  744425,  744576,  750081,  750595,  750776,  751617,  752216,
        752250,  752257,  752266,  752704,  752762,  752793,  752896,  753409,  753424,  753433,
        753442,  753448,  753538,  753552,  753665,  802752,  802817,  812720,  813057,  813128,
        884609,  884640,  884649,  884704,  884713,  884728,  884737,  887064,  887185,  887192,
        887425,  887448,  887465,  887472,  887585,  887616,  887681,  890848,  909313,  910168,
        910209,  910312,  910337,  910408,  910465,  910544,  910570,  910584,  948226,  948592,
        948610,  948792,  953130,  953168,  953194,  953240,  953306,  953368,  953386,  953440,
        953682,  953712,  954898,  954920,  955907,  956064,  956163,  956320,  957187,  957384,
        958465,  959144,  959153,  959720,  959729,  959744,  959761,  959768,  959785,  959800,
        959817,  959848,  959857,  959952,  959961,  959968,  959977,  960032,  960041,  960560,
        960569,  960600,  960617,  960680,  960689,  960744,  960753,  960976,  960985,  961016,
        961025,  961064,  961073,  961080,  961105,  961160,  961169,  963888,  963905,  964104,
        964113,  964312,  964321,  964568,  964577,  964776,  964785,  965032,  965041,  965240,
        965249,  965496,  965505,  965704,  965713,  965960,  965969,  966168,  966177,  966240,
        966259,  966656,  970754,  971192,  971226,  971624,  971690,  971696,  971810,  971816,
        971994,  972032,  972042,  972160,  980993,  981240,  981289,  981336,  983042,  983096,
        983106,  983240,  983258,  983312,  983322,  983336,  983346,  983384,  983425,  983920,
        984186,  984192,  985089,  985448,  985474,  985529,  985584,  985603,  985680,  985713,
        985720,  988289,  988530,  988536,  988673,  989026,  989059,  989136,  992897,  993122,
        993155,  993232,  999169,  999224,  999233,  999264,  999273,  999288,  999297,  999416,
        999425,  1001000, 1001019, 1001090, 1001144, 1001473, 1002018, 1002073, 1002080, 1002115,
        1002192, 1008523, 1008992, 1009003, 1009024, 1009035, 1009064, 1009675, 1010032, 1010043,
        1010160, 1011713, 1011744, 1011753, 1011968, 1011977, 1011992, 1012001, 1012008, 1012025,
        1012032, 1012041, 1012120, 1012129, 1012160, 1012169, 1012176, 1012185, 1012192, 1012241,
        1012248, 1012281, 1012288, 1012297, 1012304, 1012313, 1012320, 1012329, 1012352, 1012361,
        1012376, 1012385, 1012392, 1012409, 1012416, 1012425, 1012432, 1012441, 1012448, 1012457,
        1012464, 1012473, 1012480, 1012489, 1012504, 1012513, 1012520, 1012537, 1012568, 1012577,
        1012632, 1012641, 1012672, 1012681, 1012712, 1012721, 1012728, 1012737, 1012816, 1012825,
        1012960, 1013001, 1013024, 1013033, 1013072, 1013081, 1013216, 1017859, 1017960, 1040259,
        1040336, 1048577, 1390336, 1390593, 1423824, 1423873, 1425648, 1425665, 1471760, 1471873,
        1531656, 1556481, 1560816, 1572865, 1612376, 1612417, 1645952, 7342082, 7344000,
    };
    size_t lo = 0, hi = sizeof(transitions) / sizeof(*transitions);
    while (lo + 1 < hi) {
        size_t mid = (lo + hi) / 2;
        if ((transitions[mid] >> 3) <= cp)
            lo = mid;
        else
            hi = mid;
    }
    return transitions[lo] & 7;
}
