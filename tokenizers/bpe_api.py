"""Small ctypes adapter for testing and timing the public C API."""
from array import array
import ctypes as c
from pathlib import Path

ROOT = Path(__file__).resolve().parent
lib = c.CDLL(str(ROOT / "libbpe.so"))
u32, size, ptr = c.c_uint32, c.c_size_t, c.c_void_p
MARKERS = (b"<|bos|>", b"<|eos|>", b"<|pad|>")


class Policy(c.Structure):
    _fields_ = [("allow", c.c_uint64), ("reject", c.c_int)]


class Input(c.Structure):
    _fields_ = [("data", ptr), ("n", size)]


class Buffer(c.Structure):
    _fields_ = [("data", ptr), ("n", size), ("cap", size)]


class Config(c.Structure):
    _fields_ = [("vocab", u32), ("nspecial", u32), ("special", c.POINTER(c.c_char_p)),
                ("min_freq", c.c_uint64), ("spanish", c.c_int), ("policy", Policy)]


def bind(name, result, *args):
    fn = getattr(lib, "bpe_" + name)
    fn.restype = result
    fn.argtypes = args
    return fn


error = bind("error", c.c_char_p, c.c_int)
train = bind("train", c.c_int, c.POINTER(ptr), c.POINTER(Config), c.POINTER(Input), size, u32)
batch = bind("batch", c.c_int, ptr, c.POINTER(Input), c.POINTER(Buffer), size, u32,
             c.c_int, c.c_int, Policy)
release = bind("release", None, c.POINTER(Buffer))
free = bind("free", None, ptr)
save = bind("save", c.c_int, ptr, c.c_char_p)
load = bind("load", c.c_int, c.POINTER(ptr), c.c_char_p)
vocab = bind("vocab", u32, ptr)
token = bind("token", c.c_int, ptr, u32, c.POINTER(Input))


def check(status):
    if status:
        raise ValueError(error(status).decode())


class Records:
    def __init__(self, rows, decode=False):
        self.items = (Input * len(rows))()
        if decode:
            self.data = [array("I", row) for row in rows]
            for i, row in enumerate(self.data):
                self.items[i] = Input(*row.buffer_info())
        else:
            self.data = [r.encode() if isinstance(r, str) else r for r in rows]
            for i, row in enumerate(self.data):
                self.items[i] = Input(c.cast(c.c_char_p(row), ptr), len(row))


class Model:
    def __init__(self, path=None):
        self.handle = ptr()
        if path is not None:
            check(load(c.byref(self.handle), str(path).encode()))

    def close(self):
        if self.handle:
            free(self.handle)
            self.handle = ptr()

    def __del__(self):
        self.close()

    @classmethod
    def fit(cls, rows, target, workers=1, markers=MARKERS, minimum=2, spanish=True, policy=Policy()):
        model = cls()
        data = rows if isinstance(rows, Records) else Records(rows)
        names = (c.c_char_p * len(markers))(*markers)
        cfg = Config(target, len(markers), names, minimum, spanish, policy)
        check(train(c.byref(model.handle), c.byref(cfg), data.items, len(data.items), workers))
        return model

    def save(self, path):
        check(save(self.handle, str(path).encode()))

    def __len__(self):
        return vocab(self.handle) if self.handle else 0

    def piece(self, idx):
        view = Input()
        check(token(self.handle, idx, c.byref(view)))
        return c.string_at(view.data, view.n)

    def convert(self, rows, workers=1, decode=False, skip=False, policy=Policy()):
        job = NativeBatch(self, rows, decode)
        try:
            job.run(workers, skip, policy)
            return job.result()
        finally:
            job.close()


class NativeBatch:
    """Hold input and reusable output buffers outside native timing loops."""
    def __init__(self, model, rows, decode=False):
        self.model, self.decode = model, decode
        self.inputs = Records(rows, decode)
        self.outputs = (Buffer * len(rows))()

    def run(self, workers=1, skip=False, policy=Policy()):
        check(batch(self.model.handle, self.inputs.items, self.outputs, len(self.outputs),
                    workers, self.decode, skip, policy))

    def result(self):
        if self.decode:
            return [c.string_at(b.data, b.n) for b in self.outputs]
        return [array("I", c.string_at(b.data, b.n * 4)).tolist() for b in self.outputs]

    def close(self):
        for buf in self.outputs:
            release(c.byref(buf))
