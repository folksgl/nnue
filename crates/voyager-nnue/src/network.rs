//! The net file format (format 1, arch 2 or arch 1) and the parsed, aligned [`Network`].
//!
//! All integers are little-endian:
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0 | 4 | magic `VYNN` |
//! | 4 | 4 | `format_version` (u32) = 1 |
//! | 8 | 4 | `arch_id` (u32) = 2 (or 1) |
//! | 12 | 4 | payload length in bytes (u32) |
//! | 16 | 6,291,456 | feature-transformer weights, i16 `[FEATURES][HIDDEN]` (feature-major) |
//! | … | 1,024 | feature-transformer biases, i16 `[HIDDEN]` |
//! | … | 16,384 | output weights, i16 `[OUTPUT_BUCKETS][2][HIDDEN]` (side to move, then other) |
//! | … | 32 | output biases, i32 `[OUTPUT_BUCKETS]`, at scale QA·QB |
//! | end − 8 | 8 | FNV-1a 64 of every preceding byte (u64) |
//!
//! An arch-1 file is the same with `INPUTS` rows of feature-transformer weights (786,432 bytes)
//! instead of `FEATURES`. [`Network::from_bytes`] copies them into every king bucket.

use core::fmt;

use crate::{FEATURES, HIDDEN, INPUTS, OUTPUT_BUCKETS, QA};

const MAGIC: [u8; 4] = *b"VYNN";
const FORMAT_VERSION: u32 = 1;
const ARCH_ID: u32 = 2;
/// The architecture without king buckets (crate 0.1.0), still read.
const ARCH1: u32 = 1;
const HEADER: usize = 16;

/// Payload bytes for a net with `rows` feature-transformer rows.
const fn payload(rows: usize) -> usize {
    2 * (rows * HIDDEN + HIDDEN + OUTPUT_BUCKETS * 2 * HIDDEN) + 4 * OUTPUT_BUCKETS
}

const PAYLOAD: usize = payload(FEATURES);
const FILE_SIZE: usize = HEADER + PAYLOAD + 8;
const ARCH1_PAYLOAD: usize = payload(INPUTS);
const ARCH1_FILE_SIZE: usize = HEADER + ARCH1_PAYLOAD + 8;

/// At most this many features are active at once (32 pieces on the board).
const MAX_ACTIVE: usize = 32;
/// Output weights must satisfy `|w| * QA <= i16::MAX` so that the SCReLU product fits in i16.
const MAX_OUTPUT_WEIGHT: i16 = (i16::MAX as i32 / QA) as i16;

/// Why a net could not be loaded or encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input is shorter than the header.
    Truncated {
        /// Length of the input.
        len: usize,
    },
    /// The input does not start with `VYNN`.
    BadMagic,
    /// The file's format version is not the one this crate version reads.
    UnsupportedFormat {
        /// Version found in the file.
        found: u32,
    },
    /// The file's architecture is not the one this crate version implements.
    UnsupportedArch {
        /// Architecture id found in the file.
        found: u32,
    },
    /// The input's length (or the header's payload length) is wrong for this architecture.
    WrongLength {
        /// Expected length in bytes.
        expected: usize,
        /// Length found.
        found: usize,
    },
    /// The trailing checksum does not match the content.
    ChecksumMismatch {
        /// Checksum stored in the file.
        stored: u64,
        /// Checksum of the content.
        computed: u64,
    },
    /// A feature-transformer neuron could overflow i16 with 32 active features from one king
    /// bucket.
    AccumulatorOverflow {
        /// The neuron's index.
        neuron: usize,
        /// Its worst-case |bias| + sum of its 32 largest |weights| within one bucket.
        bound: i64,
    },
    /// An output weight is outside ±`i16::MAX / QA`.
    OutputWeightRange {
        /// The output bucket.
        bucket: usize,
        /// Index within the bucket's 1,024 weights.
        index: usize,
        /// The weight.
        value: i16,
    },
    /// [`encode`] was given a slice of the wrong length.
    EncodeLength {
        /// Which parameter.
        what: &'static str,
        /// Expected number of elements.
        expected: usize,
        /// Number given.
        found: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated { len } => write!(f, "net is truncated ({len} bytes)"),
            Error::BadMagic => write!(f, "not a voyager-nnue net (bad magic)"),
            Error::UnsupportedFormat { found } => write!(
                f,
                "net format version {found} is not supported (expected {FORMAT_VERSION})"
            ),
            Error::UnsupportedArch { found } => {
                write!(
                    f,
                    "net architecture {found} is not supported (expected {ARCH_ID} or {ARCH1})"
                )
            }
            Error::WrongLength { expected, found } => {
                write!(
                    f,
                    "net has the wrong length: {found} bytes, expected {expected}"
                )
            }
            Error::ChecksumMismatch { stored, computed } => write!(
                f,
                "net checksum mismatch: stored {stored:#018x}, computed {computed:#018x}"
            ),
            Error::AccumulatorOverflow { neuron, bound } => write!(
                f,
                "feature-transformer neuron {neuron} could overflow i16 (bound {bound})"
            ),
            Error::OutputWeightRange {
                bucket,
                index,
                value,
            } => write!(
                f,
                "output weight {value} (bucket {bucket}, index {index}) is outside \
                 ±{MAX_OUTPUT_WEIGHT}"
            ),
            Error::EncodeLength {
                what,
                expected,
                found,
            } => {
                write!(f, "{what} has {found} elements, expected {expected}")
            }
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row([i16; HIDDEN]);

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct OutputBucket {
    us: [i16; HIDDEN],
    them: [i16; HIDDEN],
}

/// A parsed, validated net in 64-byte-aligned storage. Shared read-only by all threads.
pub struct Network {
    ft_weights: Box<[Row]>,
    ft_bias: Box<Row>,
    out_weights: Box<[OutputBucket]>,
    out_bias: [i32; OUTPUT_BUCKETS],
}

impl fmt::Debug for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Network").finish_non_exhaustive()
    }
}

/// FNV-1a, 64-bit.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Little-endian reader over a slice whose length has already been checked.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.bytes.split_at(N);
        self.bytes = rest;
        let mut out = [0; N];
        out.copy_from_slice(head);
        out
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }

    fn i16s(&mut self, out: &mut [i16]) {
        for v in out {
            *v = i16::from_le_bytes(self.take());
        }
    }
}

impl Network {
    /// Size of an arch-2 net file in bytes.
    pub const FILE_SIZE: usize = FILE_SIZE;
    /// Size of an arch-1 net file (no king buckets) in bytes.
    pub const ARCH1_FILE_SIZE: usize = ARCH1_FILE_SIZE;

    /// Parses and validates a net. Accepts unaligned input (as `include_bytes!` gives) and copies
    /// it into aligned storage. Malformed or wrong-version input returns an error; it never
    /// panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, Error> {
        if bytes.len() < HEADER {
            return Err(Error::Truncated { len: bytes.len() });
        }
        if bytes[..4] != MAGIC {
            return Err(Error::BadMagic);
        }
        let mut r = Reader { bytes: &bytes[4..] };
        let format = r.u32();
        if format != FORMAT_VERSION {
            return Err(Error::UnsupportedFormat { found: format });
        }
        let arch = r.u32();
        let (rows, expected_payload, file_size) = match arch {
            ARCH_ID => (FEATURES, PAYLOAD, FILE_SIZE),
            ARCH1 => (INPUTS, ARCH1_PAYLOAD, ARCH1_FILE_SIZE),
            _ => return Err(Error::UnsupportedArch { found: arch }),
        };
        let payload = r.u32() as usize;
        if payload != expected_payload {
            return Err(Error::WrongLength {
                expected: expected_payload,
                found: payload,
            });
        }
        if bytes.len() != file_size {
            return Err(Error::WrongLength {
                expected: file_size,
                found: bytes.len(),
            });
        }
        let (content, trailer) = bytes.split_at(file_size - 8);
        let mut stored = [0; 8];
        stored.copy_from_slice(trailer);
        let stored = u64::from_le_bytes(stored);
        let computed = fnv1a64(content);
        if stored != computed {
            return Err(Error::ChecksumMismatch { stored, computed });
        }

        let mut r = Reader {
            bytes: &content[HEADER..],
        };
        let mut ft_weights = vec![Row([0; HIDDEN]); FEATURES].into_boxed_slice();
        for row in ft_weights[..rows].iter_mut() {
            r.i16s(&mut row.0);
        }
        // Arch 1 has one bucket's rows: every bucket gets a copy, which evaluates exactly as 0.1.0.
        for bucket in 1..FEATURES / rows {
            ft_weights.copy_within(..rows, bucket * rows);
        }
        let mut ft_bias = Box::new(Row([0; HIDDEN]));
        r.i16s(&mut ft_bias.0);
        let blank = OutputBucket {
            us: [0; HIDDEN],
            them: [0; HIDDEN],
        };
        let mut out_weights = vec![blank; OUTPUT_BUCKETS].into_boxed_slice();
        for bucket in out_weights.iter_mut() {
            r.i16s(&mut bucket.us);
            r.i16s(&mut bucket.them);
        }
        let mut out_bias = [0; OUTPUT_BUCKETS];
        for b in &mut out_bias {
            *b = r.u32() as i32;
        }

        let net = Network {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        };
        net.check_ranges()?;
        Ok(net)
    }

    /// Rejects nets whose quantized values could leave the ranges the kernels assume.
    ///
    /// A perspective's active features all share its king's bucket, so each neuron's worst case
    /// is the largest over the buckets of its 32 largest weights within one bucket.
    fn check_ranges(&self) -> Result<(), Error> {
        let mut column = [0i64; INPUTS];
        for neuron in 0..HIDDEN {
            let mut bound = 0;
            for bucket in self.ft_weights.chunks(INPUTS) {
                for (c, row) in column.iter_mut().zip(bucket) {
                    *c = i64::from(row.0[neuron]).abs();
                }
                column.select_nth_unstable_by(MAX_ACTIVE - 1, |a, b| b.cmp(a));
                bound = bound.max(column[..MAX_ACTIVE].iter().sum::<i64>());
            }
            let bound = i64::from(self.ft_bias.0[neuron]).abs() + bound;
            if bound > i64::from(i16::MAX) {
                return Err(Error::AccumulatorOverflow { neuron, bound });
            }
        }
        for (bucket, w) in self.out_weights.iter().enumerate() {
            for (index, &value) in w.us.iter().chain(&w.them).enumerate() {
                if !(-MAX_OUTPUT_WEIGHT..=MAX_OUTPUT_WEIGHT).contains(&value) {
                    return Err(Error::OutputWeightRange {
                        bucket,
                        index,
                        value,
                    });
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn ft_row(&self, feature: usize) -> &[i16; HIDDEN] {
        &self.ft_weights[feature].0
    }

    #[inline]
    pub(crate) fn ft_bias(&self) -> &[i16; HIDDEN] {
        &self.ft_bias.0
    }

    #[inline]
    pub(crate) fn out_weights(&self, bucket: usize) -> (&[i16; HIDDEN], &[i16; HIDDEN]) {
        let b = &self.out_weights[bucket];
        (&b.us, &b.them)
    }

    #[inline]
    pub(crate) fn out_bias(&self, bucket: usize) -> i32 {
        self.out_bias[bucket]
    }
}

fn check_len(what: &'static str, expected: usize, found: usize) -> Result<(), Error> {
    if expected == found {
        Ok(())
    } else {
        Err(Error::EncodeLength {
            what,
            expected,
            found,
        })
    }
}

/// Builds a format-1 net file from quantized parameters, and validates it as
/// [`Network::from_bytes`] would.
///
/// - `ft_weights`: `FEATURES * HIDDEN` for an arch-2 file, or `INPUTS * HIDDEN` for an arch-1
///   file (no king buckets), feature-major (all of feature 0's weights first).
/// - `ft_bias`: `HIDDEN`.
/// - `out_weights`: `OUTPUT_BUCKETS * 2 * HIDDEN`; per bucket, the side to move's `HIDDEN`
///   weights, then the other side's.
/// - `out_bias`: `OUTPUT_BUCKETS`, at scale QA·QB.
pub fn encode(
    ft_weights: &[i16],
    ft_bias: &[i16],
    out_weights: &[i16],
    out_bias: &[i32],
) -> Result<Vec<u8>, Error> {
    let (arch, payload, file_size) = if ft_weights.len() == INPUTS * HIDDEN {
        (ARCH1, ARCH1_PAYLOAD, ARCH1_FILE_SIZE)
    } else {
        check_len("ft_weights", FEATURES * HIDDEN, ft_weights.len())?;
        (ARCH_ID, PAYLOAD, FILE_SIZE)
    };
    check_len("ft_bias", HIDDEN, ft_bias.len())?;
    check_len(
        "out_weights",
        OUTPUT_BUCKETS * 2 * HIDDEN,
        out_weights.len(),
    )?;
    check_len("out_bias", OUTPUT_BUCKETS, out_bias.len())?;

    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&arch.to_le_bytes());
    out.extend_from_slice(&(payload as u32).to_le_bytes());
    for v in ft_weights.iter().chain(ft_bias).chain(out_weights) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in out_bias {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let checksum = fnv1a64(&out);
    out.extend_from_slice(&checksum.to_le_bytes());

    Network::from_bytes(&out)?;
    Ok(out)
}
