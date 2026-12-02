//! AVX-512 kernels (x86-64-v4, `avx512bw`).

use core::arch::x86_64::*;

use crate::{HIDDEN, QA};

const LANES: usize = 32;
const _: () = assert!(HIDDEN.is_multiple_of(LANES));

/// See [`super::scalar::apply`].
#[inline]
pub(crate) fn apply<'r>(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    add: impl AsRef<[&'r [i16; HIDDEN]]>,
    sub: impl AsRef<[&'r [i16; HIDDEN]]>,
) {
    let (add, sub) = (add.as_ref(), sub.as_ref());
    for i in (0..HIDDEN).step_by(LANES) {
        // SAFETY: AVX-512 BW is enabled at compile time (this module is cfg-gated on it), and
        // `i + LANES <= HIDDEN`, so every 64-byte load and store stays inside its array.
        unsafe {
            let mut v = _mm512_loadu_si512(src.as_ptr().add(i).cast());
            for a in add {
                v = _mm512_add_epi16(v, _mm512_loadu_si512(a.as_ptr().add(i).cast()));
            }
            for s in sub {
                v = _mm512_sub_epi16(v, _mm512_loadu_si512(s.as_ptr().add(i).cast()));
            }
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), v);
        }
    }
}

/// See [`super::scalar::screlu_dot`].
#[inline]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    // SAFETY: as in `apply`; loads cover `i..i + LANES` with `i + LANES <= HIDDEN`.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA as i16);
        let mut sum = _mm512_setzero_si512();
        for i in (0..HIDDEN).step_by(LANES) {
            let v = _mm512_loadu_si512(acc.as_ptr().add(i).cast());
            let w = _mm512_loadu_si512(weights.as_ptr().add(i).cast());
            let c = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            let cw = _mm512_mullo_epi16(c, w);
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(c, cw));
        }
        _mm512_reduce_add_epi32(sum)
    }
}
