//! Portable kernels. They define the exact semantics the SIMD paths must reproduce.

use crate::{HIDDEN, QA};

/// `dst = src + Σ add - Σ sub`, lane by lane, wrapping in i16.
#[inline]
pub(crate) fn apply(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    add: &[&[i16; HIDDEN]],
    sub: &[&[i16; HIDDEN]],
) {
    for i in 0..HIDDEN {
        let mut v = src[i];
        for a in add {
            v = v.wrapping_add(a[i]);
        }
        for s in sub {
            v = v.wrapping_sub(s[i]);
        }
        dst[i] = v;
    }
}

/// `Σ c · (c·w)` with `c = clamp(acc, 0, QA)`. The inner product `c·w` wraps in i16 and the
/// outer sum wraps in i32, mirroring `mullo_epi16` followed by `madd_epi16`.
#[inline]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    let mut sum = 0i32;
    for (&v, &w) in acc.iter().zip(weights) {
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(w);
        sum = sum.wrapping_add(i32::from(c) * i32::from(cw));
    }
    sum
}
