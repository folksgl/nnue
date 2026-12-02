//! NNUE inference for the Voyager chess engine.
//!
//! The crate owns the net's arithmetic: the file format, quantization, feature indexing, SIMD and
//! the forward pass. The engine owns accumulator storage, the choice of which features a move
//! changes, and when to refresh rather than update.
//!
//! # Architecture (format 1, arch 2)
//!
//! - Inputs: 768 = 2 relative colours × 6 piece kinds × 64 squares, seen from each perspective,
//!   mirrored horizontally when that perspective's king is on files e–h, in one of 8 king buckets
//!   ([`KING_BUCKET_LAYOUT`]) chosen by that perspective's king: 6,144 features in all.
//! - Feature transformer: 6,144 → 512, i16, shared by both perspectives (QA = 255).
//! - Activation: SCReLU, `clamp(x, 0, QA)²`.
//! - Output: `[side to move | other side]` (1,024) → 1, eight buckets by piece count (QB = 64).
//! - Result: centipawns from the side to move's point of view (SCALE = 280).
//!
//! Arch-1 files (crate 0.1.0: the same net with no king buckets) still load. Their feature
//! transformer is copied into every bucket, so they evaluate bit-identically to 0.1.0.
//!
//! # Determinism
//!
//! All arithmetic is integer and wraps on overflow, in the scalar path and in every SIMD path.
//! Wrapping addition is associative, so the scalar, AVX2 and AVX-512 builds give bit-identical
//! accumulators and outputs, and an incremental update always equals a refresh.
//!
//! The instruction path is chosen at compile time from `target_feature` (`avx512bw`, then
//! `avx2`, else scalar); there is no runtime CPU dispatch.

#![deny(missing_docs)]

mod network;
mod simd;

pub use network::{Error, Network, encode};

/// Number of piece-square input features in one king bucket.
pub const INPUTS: usize = 768;
/// Number of king buckets.
pub const KING_BUCKETS: usize = 8;
/// Number of feature-transformer rows: [`INPUTS`] per king bucket.
pub const FEATURES: usize = INPUTS * KING_BUCKETS;
/// The king bucket of each square of the mirrored half-board, indexed `rank * 4 + file`, where
/// `file` 0–3 stands for the file pairs a/h, b/g, c/f and d/e. Ranks are the perspective's own:
/// rank 0 is its back rank.
///
/// | | a/h | b/g | c/f | d/e |
/// |---|---|---|---|---|
/// | rank 1 | 0 | 1 | 2 | 3 |
/// | rank 2 | 4 | 4 | 5 | 5 |
/// | rank 3 | 6 | 6 | 6 | 6 |
/// | ranks 4–8 | 7 | 7 | 7 | 7 |
#[rustfmt::skip]
pub const KING_BUCKET_LAYOUT: [u8; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];
/// Width of one perspective's accumulator.
pub const HIDDEN: usize = 512;
/// Number of output buckets, selected by piece count.
pub const OUTPUT_BUCKETS: usize = 8;
/// Quantization scale of the feature transformer (and of the SCReLU clamp).
pub const QA: i32 = 255;
/// Quantization scale of the output weights.
pub const QB: i32 = 64;
/// Scale from the net's raw output to centipawns: the trainer's `eval_scale`, fitted so that
/// `sigmoid(cp / SCALE)` best predicts game results on the training data (K = 277.7).
pub const SCALE: i32 = 280;

/// A side, encoded as Voyager encodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    /// White = 0.
    White = 0,
    /// Black = 1.
    Black = 1,
}

impl Color {
    /// The other side.
    #[inline]
    #[must_use]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

/// A piece kind, encoded as Voyager encodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceKind {
    /// Pawn = 0.
    Pawn = 0,
    /// Knight = 1.
    Knight = 1,
    /// Bishop = 2.
    Bishop = 2,
    /// Rook = 3.
    Rook = 3,
    /// Queen = 4.
    Queen = 4,
    /// King = 5.
    King = 5,
}

impl PieceKind {
    /// All kinds, in encoding order.
    pub const ALL: [PieceKind; 6] = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::Queen,
        PieceKind::King,
    ];
}

/// A coloured piece, stored as `color * 6 + kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Piece(u8);

impl Piece {
    /// The piece of `kind` belonging to `color`.
    #[inline]
    #[must_use]
    pub const fn new(color: Color, kind: PieceKind) -> Piece {
        Piece(color as u8 * 6 + kind as u8)
    }

    /// The piece's colour.
    #[inline]
    #[must_use]
    pub const fn color(self) -> Color {
        if self.0 < 6 {
            Color::White
        } else {
            Color::Black
        }
    }

    /// The piece's kind.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> PieceKind {
        PieceKind::ALL[(self.0 % 6) as usize]
    }
}

/// True if `square`'s file is e–h, where the perspective's king triggers horizontal mirroring.
#[inline]
const fn mirrored(king_square: u8) -> bool {
    king_square & 7 >= 4
}

/// `square` seen from `perspective`: ranks flipped for Black.
#[inline]
const fn relative(perspective: Color, square: u8) -> u8 {
    match perspective {
        Color::White => square & 63,
        Color::Black => (square ^ 56) & 63,
    }
}

/// The bucket of a king on `relative_square` (already flipped to its perspective).
#[inline]
const fn bucket_of(relative_square: u8) -> usize {
    let file = relative_square & 7;
    let half = if file >= 4 { 7 - file } else { file };
    KING_BUCKET_LAYOUT[((relative_square >> 3) * 4 + half) as usize] as usize
}

/// The king bucket of `perspective` when its king is on `king_square`, from
/// [`KING_BUCKET_LAYOUT`].
#[inline]
#[must_use]
pub const fn king_bucket(perspective: Color, king_square: u8) -> usize {
    bucket_of(relative(perspective, king_square))
}

/// The feature index of `piece` on `square`, seen from `perspective`, whose king is on
/// `king_square`. Squares are little-endian rank-file: a1 = 0, h1 = 7, h8 = 63.
///
/// The board is flipped vertically for Black and mirrored horizontally when the perspective's
/// king is on files e–h. The result is `king_bucket * INPUTS` plus the piece-square index, so it
/// is always in `0..FEATURES`.
#[inline]
#[must_use]
pub fn feature_index(perspective: Color, piece: Piece, square: u8, king_square: u8) -> usize {
    debug_assert!(square < 64 && king_square < 64);
    let king = relative(perspective, king_square);
    let mut sq = relative(perspective, square);
    if mirrored(king) {
        sq ^= 7;
    }
    let colour = usize::from(piece.color() != perspective);
    bucket_of(king) * INPUTS + colour * 384 + piece.kind() as usize * 64 + sq as usize
}

/// Does `perspective`'s king moving from `from` to `to` invalidate that perspective's
/// accumulator? True exactly when the move crosses between files a–d and e–h or changes the
/// king's bucket.
///
/// Only the moving side's own perspective is affected; the other perspective can always be
/// updated incrementally.
#[inline]
#[must_use]
pub fn needs_refresh(perspective: Color, from: u8, to: u8) -> bool {
    let (from, to) = (relative(perspective, from), relative(perspective, to));
    mirrored(from) != mirrored(to) || bucket_of(from) != bucket_of(to)
}

/// The compiled instruction path: `"avx512"`, `"avx2"` or `"scalar"`.
#[must_use]
pub const fn simd_path() -> &'static str {
    simd::path()
}

/// The output bucket for a position with `piece_count` pieces (kings included).
#[inline]
#[must_use]
pub fn output_bucket(piece_count: u8) -> usize {
    (usize::from(piece_count.clamp(2, 32)) - 2) / 4
}

/// One perspective's feature-transformer output: `HIDDEN` i16 values, 64-byte aligned.
///
/// Fixed size, no heap allocation, cheap to copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Accumulator {
    vals: [i16; HIDDEN],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator { vals: [0; HIDDEN] }
    }
}

/// Feature rows applied in one kernel pass; longer lists are processed in batches.
const BATCH: usize = 32;

impl Accumulator {
    /// Size of one accumulator in bytes.
    pub const SIZE_BYTES: usize = core::mem::size_of::<Accumulator>();

    /// The raw values, for tests and diagnostics.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[i16; HIDDEN] {
        &self.vals
    }

    /// Recomputes from scratch: bias plus the row of every piece on the board (kings included).
    #[inline]
    pub fn refresh(
        &mut self,
        net: &Network,
        perspective: Color,
        pieces: &[(Piece, u8)],
        king_square: u8,
    ) {
        let mut rows = [net.ft_row(0); BATCH];
        let mut first = true;
        for chunk in pieces.chunks(BATCH) {
            for (row, &(piece, sq)) in rows.iter_mut().zip(chunk) {
                *row = net.ft_row(feature_index(perspective, piece, sq, king_square));
            }
            if first {
                simd::apply(&mut self.vals, net.ft_bias(), &rows[..chunk.len()], []);
            } else {
                let partial = self.vals;
                simd::apply(&mut self.vals, &partial, &rows[..chunk.len()], []);
            }
            first = false;
        }
        if first {
            self.vals = *net.ft_bias();
        }
    }

    /// Sets `self = parent + added - removed` in one pass. `king_square` is `perspective`'s king
    /// square after the move; call [`Accumulator::refresh`] instead when [`needs_refresh`] says so.
    ///
    /// The lists a move produces (one added row, and one or two removed; two of each for castling)
    /// run a kernel compiled for exactly that many rows. Any other lists take the general path.
    #[inline]
    pub fn update_from(
        &mut self,
        parent: &Accumulator,
        net: &Network,
        perspective: Color,
        added: &[(Piece, u8)],
        removed: &[(Piece, u8)],
        king_square: u8,
    ) {
        let row = |&(piece, sq): &(Piece, u8)| {
            net.ft_row(feature_index(perspective, piece, sq, king_square))
        };
        let (dst, src) = (&mut self.vals, &parent.vals);
        match (added, removed) {
            ([a], [r]) => simd::apply(dst, src, [row(a)], [row(r)]),
            ([a], [r1, r2]) => simd::apply(dst, src, [row(a)], [row(r1), row(r2)]),
            ([a1, a2], [r1, r2]) => simd::apply(dst, src, [row(a1), row(a2)], [row(r1), row(r2)]),
            _ => self.update_batched(parent, net, perspective, added, removed, king_square),
        }
    }

    /// [`Accumulator::update_from`] for lists of any length, [`BATCH`] rows at a time.
    fn update_batched(
        &mut self,
        parent: &Accumulator,
        net: &Network,
        perspective: Color,
        added: &[(Piece, u8)],
        removed: &[(Piece, u8)],
        king_square: u8,
    ) {
        let mut add = [net.ft_row(0); BATCH];
        let mut sub = [net.ft_row(0); BATCH];
        let (mut a, mut r) = (added, removed);
        let mut first = true;
        // A normal move fits in one batch; longer lists continue from the partial result.
        while first || !a.is_empty() || !r.is_empty() {
            let (na, nr) = (a.len().min(BATCH), r.len().min(BATCH));
            for (row, &(piece, sq)) in add.iter_mut().zip(&a[..na]) {
                *row = net.ft_row(feature_index(perspective, piece, sq, king_square));
            }
            for (row, &(piece, sq)) in sub.iter_mut().zip(&r[..nr]) {
                *row = net.ft_row(feature_index(perspective, piece, sq, king_square));
            }
            if first {
                simd::apply(&mut self.vals, &parent.vals, &add[..na], &sub[..nr]);
            } else {
                let partial = self.vals;
                simd::apply(&mut self.vals, &partial, &add[..na], &sub[..nr]);
            }
            (a, r) = (&a[na..], &r[nr..]);
            first = false;
        }
    }
}

/// Forward pass. Returns centipawns from the side to move's point of view.
///
/// `us` is the side to move's accumulator and `them` the other side's; `piece_count` counts every
/// piece on the board, kings included (values outside 2..=32 are clamped).
#[inline]
#[must_use]
pub fn evaluate(net: &Network, us: &Accumulator, them: &Accumulator, piece_count: u8) -> i32 {
    let bucket = output_bucket(piece_count);
    let (w_us, w_them) = net.out_weights(bucket);
    let sum = simd::screlu_dot(&us.vals, w_us).wrapping_add(simd::screlu_dot(&them.vals, w_them));
    let raw = i64::from(sum / QA) + i64::from(net.out_bias(bucket));
    // |raw| < 2^32, so neither the multiplication nor the cast can overflow.
    (raw * i64::from(SCALE) / i64::from(QA * QB)) as i32
}

#[cfg(test)]
mod tests;
