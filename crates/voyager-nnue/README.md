# voyager-nnue

NNUE inference for the Voyager chess engine. The crate owns the net file
format, quantization, feature indexing, SIMD and the forward pass; the engine owns accumulator
storage, which features a move changes, and when to refresh.

Licensed under MIT OR Apache-2.0. No dependencies.

## Architecture (format 1, arch 2)

| | |
|---|---|
| Inputs | 768 per king bucket and perspective: 2 relative colours × 6 kinds × 64 squares; ranks flipped for Black; files mirrored when that perspective's king is on e–h |
| King buckets | 8, chosen by the perspective's own king on the mirrored half-board ([`KING_BUCKET_LAYOUT`]): one per back-rank file pair (a/h, b/g, c/f, d/e), two on the second rank (a–b, c–d), one for the third rank, one for ranks 4–8 |
| Feature transformer | 6,144 → 512, i16, shared by both perspectives (QA = 255) |
| Activation | SCReLU, `clamp(x, 0, 255)²` |
| Output | 1,024 → 1, 8 buckets by `(piece_count − 2) / 4` (QB = 64) |
| Result | centipawns, side to move's point of view (SCALE = 280) |
| Accumulator | 1,024 bytes per perspective, 64-byte aligned, `Copy`, no heap |
| Net file | 6,308,920 bytes |

Refreshes: [`needs_refresh`] is true when a king crosses between files a–d and e–h or changes
bucket, for that king's own perspective only. Castling on either side refreshes. `evaluate` needs
only the piece count.

**Arch-1 nets** (crate 0.1.0: the same net without king buckets, 803,896 bytes) still load. Their
feature transformer is copied into every bucket, so they evaluate bit-identically to 0.1.0.
`encode` writes an arch-1 file when given 768 rows of weights.

## Encodings

Squares a1 = 0 … h8 = 63; `Color::White = 0`, `Black = 1`; `PieceKind::Pawn = 0` … `King = 5`.

## Determinism

Integer-only. Every path (scalar, AVX2 with `target-cpu=x86-64-v3`, AVX-512 BW with
`x86-64-v4`) wraps on overflow identically, so results are bit-identical across builds, and an
incremental update always equals a refresh. Paths are selected at compile time; there is no runtime
dispatch. [`simd_path`] reports the compiled path.

## Use

```rust,ignore
static NET: &[u8] = include_bytes!("net.vynn");
let net = voyager_nnue::Network::from_bytes(NET)?;   // validates; never panics
acc.refresh(&net, Color::White, &pieces, white_king_sq);
child.update_from(&parent, &net, Color::White, &added, &removed, white_king_sq);
let cp = voyager_nnue::evaluate(&net, &stm_acc, &other_acc, piece_count);
```

`refresh`, `update_from`, `needs_refresh`, `feature_index` and `evaluate` never allocate, lock or
do I/O.

## Versioning

Any change that alters output for the same net bytes is a new crate version. A format or
architecture change also changes `format_version` / `arch_id` in the file header, and older crate
versions reject such files with an error.
