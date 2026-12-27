// Compile inside the pinned upstream crate so we can call private decode_bytes.
include!("../src/lib.rs");
use std::ffi::{CString, c_char, c_void};
use std::time::Instant;

#[repr(C)]
#[derive(Default)]
struct Input {
    data: *const c_void,
    n: usize,
}

impl Input {
    fn from_slice<T>(x: &[T]) -> Self {
        Self {
            data: x.as_ptr().cast(),
            n: x.len(),
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct Buffer {
    data: *mut c_void,
    n: usize,
    cap: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { bpe_release(self) }
    }
}

type ModelPtr = *mut c_void;
unsafe extern "C" {
    fn bpe_load(model: *mut ModelPtr, path: *const c_char) -> i32;
    fn bpe_vocab(model: ModelPtr) -> u32;
    fn bpe_token(model: ModelPtr, id: u32, out: *mut Input) -> i32;
    fn bench_encode(model: ModelPtr, input: Input, disable: i32, out: *mut Buffer) -> i32;
    fn bpe_decode(model: ModelPtr, input: Input, skip: i32, out: *mut Buffer) -> i32;
    fn bpe_release(buf: *mut Buffer);
    fn bench_scan(model: ModelPtr, input: Input, stats: *mut u64) -> i32;
    fn bpe_free(model: ModelPtr);
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = CString::new(args[1].as_str()).unwrap();
    let samples: usize = args[2].parse().unwrap();
    let mut m = std::ptr::null_mut();
    assert_eq!(unsafe { bpe_load(&mut m, path.as_ptr()) }, 0);
    let vocab = unsafe { bpe_vocab(m) };
    let mut ranks = Vec::new();
    let mut specials = Vec::new();
    for id in 0..vocab {
        let mut view = Input::default();
        assert_eq!(unsafe { bpe_token(m, id, &mut view) }, 0);
        let token = unsafe { std::slice::from_raw_parts(view.data.cast::<u8>(), view.n) }.to_vec();
        if (256..259).contains(&id) {
            specials.push((String::from_utf8(token).unwrap(), id));
        } else {
            ranks.push((token, id));
        }
    }
    let tik = CoreBPE::new::<_, _, Vec<(String, (Rank, Rank))>>(ranks, specials, &args[3]).unwrap();
    for domain in &args[5..] {
        let text = std::fs::read_to_string(domain).unwrap();
        if args[4] == "scan" {
            scan_only(m, &tik, &text, domain, samples);
            continue;
        }
        let ids = tik.encode_ordinary(&text);
        let input = Input::from_slice(text.as_bytes());
        let tokens = Input::from_slice(&ids);
        let encode = |disable| {
            let mut out = Buffer::default();
            assert_eq!(
                unsafe { bench_encode(m, Input { ..input }, disable, &mut out) },
                0
            );
            out
        };
        let decode = || {
            let mut out = Buffer::default();
            assert_eq!(unsafe { bpe_decode(m, Input { ..tokens }, 0, &mut out) }, 0);
            out
        };
        for disable in [0, 1] {
            let out = encode(disable);
            let actual = unsafe { std::slice::from_raw_parts(out.data.cast::<u32>(), out.n) };
            assert!(
                actual == ids,
                "ID mismatch {domain} disable={disable} at {:?}",
                actual.iter().zip(&ids).position(|(a, b)| a != b)
            );
        }
        {
            let out = decode();
            assert!(
                unsafe { std::slice::from_raw_parts(out.data.cast::<u8>(), out.n) }
                    == text.as_bytes()
            );
            assert!(tik.decode_bytes(&ids).unwrap() == text.as_bytes());
        }
        // Each call creates and drops its own output. Rotate order between passes.
        let cases = [
            ("C", "encode"),
            ("tiktoken", "encode"),
            ("no-whole", "encode"),
            ("C", "decode"),
            ("tiktoken", "decode"),
        ];
        for pass in 0..samples {
            for j in 0..cases.len() {
                let k = (j + pass * 2) % cases.len();
                let (engine, op) = cases[k];
                let start = Instant::now();
                match k {
                    0 => drop(std::hint::black_box(encode(0))),
                    1 => drop(std::hint::black_box(tik.encode_ordinary(&text))),
                    2 => drop(std::hint::black_box(encode(1))),
                    3 => drop(std::hint::black_box(decode())),
                    _ => drop(std::hint::black_box(tik.decode_bytes(&ids).unwrap())),
                }
                let seconds = start.elapsed().as_secs_f64();
                println!(
                    "native,{vocab},{domain},{engine},{op},{},{},{pass},{seconds}",
                    text.len(),
                    ids.len()
                );
            }
        }
    }
    unsafe { bpe_free(m) };
}

// Diagnostic only. Compare the sequence of span lengths via a rolling checksum.
fn scan_only(m: ModelPtr, tik: &CoreBPE, text: &str, domain: &str, samples: usize) {
    let c_scan = || {
        let mut stats = [0u64; 2];
        assert_eq!(
            unsafe { bench_scan(m, Input::from_slice(text.as_bytes()), stats.as_mut_ptr()) },
            0
        );
        stats
    };
    let rust_scan = || {
        let mut stats = [0u64; 2];
        for span in tik._get_tl_regex().find_iter(text) {
            stats[0] += 1;
            stats[1] = stats[1]
                .wrapping_mul(31)
                .wrapping_add(span.unwrap().as_str().len() as u64);
        }
        stats
    };
    let stats = c_scan();
    assert_eq!(stats, rust_scan(), "scanner mismatch in {domain}");
    for pass in 0..samples {
        for j in 0..2 {
            let c_first = (j + pass) % 2 == 0;
            let engine = if c_first { "C" } else { "tiktoken" };
            let start = Instant::now();
            let result = if c_first { c_scan() } else { rust_scan() };
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(result, stats);
            println!(
                "{domain},{engine},{},{},{pass},{seconds}",
                text.len(),
                stats[0]
            );
        }
    }
}
