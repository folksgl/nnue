use super::*;
use crate::simd::scalar;

/// xorshift64*: a small deterministic generator for test data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

struct Params {
    ft_w: Vec<i16>,
    ft_b: Vec<i16>,
    out_w: Vec<i16>,
    out_b: Vec<i32>,
}

/// Random arch-2 parameters that satisfy the loader's range checks: 1,000 + 32 · 900 < 32,767.
fn random_params(seed: u64) -> Params {
    random_params_rows(seed, FEATURES)
}

/// Random parameters with `rows` feature-transformer rows (`INPUTS` for an arch-1 net).
fn random_params_rows(seed: u64, rows: usize) -> Params {
    let mut rng = Rng(seed | 1);
    let mut ints =
        |n: usize, lo: i64, hi: i64| -> Vec<i64> { (0..n).map(|_| rng.range(lo, hi)).collect() };
    Params {
        ft_w: ints(rows * HIDDEN, -900, 900)
            .into_iter()
            .map(|v| v as i16)
            .collect(),
        ft_b: ints(HIDDEN, -1000, 1000)
            .into_iter()
            .map(|v| v as i16)
            .collect(),
        out_w: ints(OUTPUT_BUCKETS * 2 * HIDDEN, -128, 128)
            .into_iter()
            .map(|v| v as i16)
            .collect(),
        out_b: ints(OUTPUT_BUCKETS, -200_000, 200_000)
            .into_iter()
            .map(|v| v as i32)
            .collect(),
    }
}

fn random_bytes(seed: u64) -> Vec<u8> {
    let p = random_params(seed);
    encode(&p.ft_w, &p.ft_b, &p.out_w, &p.out_b).expect("random params are valid")
}

fn random_net(seed: u64) -> Network {
    Network::from_bytes(&random_bytes(seed)).expect("encoded net loads")
}

const W: Color = Color::White;
const B: Color = Color::Black;

fn p(color: Color, kind: PieceKind) -> Piece {
    Piece::new(color, kind)
}

fn startpos() -> Vec<(Piece, u8)> {
    use PieceKind::*;
    let back = [Rook, Knight, Bishop, Queen, King, Bishop, Knight, Rook];
    let mut v = Vec::new();
    for (file, &kind) in back.iter().enumerate() {
        v.push((p(W, kind), file as u8));
        v.push((p(W, Pawn), 8 + file as u8));
        v.push((p(B, Pawn), 48 + file as u8));
        v.push((p(B, kind), 56 + file as u8));
    }
    v
}

fn king_square(pieces: &[(Piece, u8)], color: Color) -> u8 {
    pieces
        .iter()
        .find(|(pc, _)| *pc == p(color, PieceKind::King))
        .map(|&(_, sq)| sq)
        .unwrap()
}

fn eval_position(net: &Network, pieces: &[(Piece, u8)], stm: Color) -> i32 {
    let mut acc = [Accumulator::default(), Accumulator::default()];
    for c in [W, B] {
        acc[c as usize].refresh(net, c, pieces, king_square(pieces, c));
    }
    evaluate(
        net,
        &acc[stm as usize],
        &acc[stm.flip() as usize],
        pieces.len() as u8,
    )
}

/// Ranks flipped and colours swapped.
fn colour_flip(pieces: &[(Piece, u8)]) -> Vec<(Piece, u8)> {
    pieces
        .iter()
        .map(|&(pc, sq)| (p(pc.color().flip(), pc.kind()), sq ^ 56))
        .collect()
}

/// A random legal-looking placement: two kings and `n` other pieces on distinct squares (pawns
/// off the back ranks).
fn random_position(rng: &mut Rng, n: usize) -> Vec<(Piece, u8)> {
    let mut used = [false; 64];
    let mut v = Vec::new();
    let mut place = |rng: &mut Rng, pc: Piece, v: &mut Vec<(Piece, u8)>| loop {
        let sq = rng.below(64) as u8;
        let pawn_rank_ok = pc.kind() != PieceKind::Pawn || (8..56).contains(&sq);
        if !used[sq as usize] && pawn_rank_ok {
            used[sq as usize] = true;
            v.push((pc, sq));
            return;
        }
    };
    place(rng, p(W, PieceKind::King), &mut v);
    place(rng, p(B, PieceKind::King), &mut v);
    for _ in 0..n {
        let color = if rng.below(2) == 0 { W } else { B };
        let kind = PieceKind::ALL[rng.below(5)];
        place(rng, p(color, kind), &mut v);
    }
    v
}

#[test]
fn sizes_and_traits() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Network>();
    assert_eq!(Accumulator::SIZE_BYTES, 1024);
    assert_eq!(core::mem::align_of::<Accumulator>(), 64);
    assert_eq!(Network::FILE_SIZE, 6_308_920);
    assert_eq!(Network::ARCH1_FILE_SIZE, 803_896);
    assert_eq!(random_bytes(1).len(), Network::FILE_SIZE);
    assert_eq!(FEATURES, INPUTS * KING_BUCKETS);
}

#[test]
fn king_bucket_layout() {
    // White's back rank: one bucket per file pair, mirrored.
    let rank1: Vec<usize> = (0..8).map(|sq| king_bucket(W, sq)).collect();
    assert_eq!(rank1, [0, 1, 2, 3, 3, 2, 1, 0]);
    let rank2: Vec<usize> = (8..16).map(|sq| king_bucket(W, sq)).collect();
    assert_eq!(rank2, [4, 4, 5, 5, 5, 5, 4, 4]);
    assert!((16..24).all(|sq| king_bucket(W, sq) == 6));
    assert!((24..64).all(|sq| king_bucket(W, sq) == 7));
    // Black counts ranks from its own side.
    assert_eq!(king_bucket(B, 60), 3, "e8 is Black's e1");
    assert_eq!(king_bucket(B, 62), 1, "g8 is Black's g1");
    assert_eq!(king_bucket(B, 0), 7, "a1 is Black's eighth rank");
    for sq in 0..64u8 {
        assert_eq!(king_bucket(W, sq), king_bucket(B, sq ^ 56));
    }
}

#[test]
fn encodings_match_voyager() {
    assert_eq!(Color::White as u8, 0);
    assert_eq!(Color::Black as u8, 1);
    assert_eq!(PieceKind::Pawn as u8, 0);
    assert_eq!(PieceKind::King as u8, 5);
    for color in [W, B] {
        for kind in PieceKind::ALL {
            let pc = p(color, kind);
            assert_eq!((pc.color(), pc.kind()), (color, kind));
        }
    }
}

#[test]
fn feature_index_layout() {
    use PieceKind::*;
    // White perspective, king on e1 (bucket 3, mirrored): a1 maps to h1.
    assert_eq!(feature_index(W, p(W, Pawn), 0, 4), 3 * INPUTS + 7);
    // King on d1: bucket 3, no mirroring.
    assert_eq!(feature_index(W, p(W, Pawn), 0, 3), 3 * INPUTS);
    // King on a1: bucket 0.
    assert_eq!(feature_index(W, p(W, Pawn), 8, 0), 8);
    // Enemy pieces start at 384 within the bucket; kind blocks are 64 wide.
    assert_eq!(
        feature_index(W, p(B, Queen), 63, 3),
        3 * INPUTS + 384 + 4 * 64 + 63
    );
    // King on e5: bucket 7, mirrored.
    assert_eq!(feature_index(W, p(W, Knight), 1, 36), 7 * INPUTS + 64 + 6);
    // Black perspective flips ranks: black's own king on e8 is relative square e1 (bucket 3),
    // mirrored → d1.
    assert_eq!(
        feature_index(B, p(B, King), 60, 60),
        3 * INPUTS + 5 * 64 + 3
    );
    let mut seen = vec![false; FEATURES];
    for persp in [W, B] {
        for pc in (0..12).map(|i| p(if i < 6 { W } else { B }, PieceKind::ALL[i % 6])) {
            for sq in 0..64 {
                for ksq in 0..64u8 {
                    let f = feature_index(persp, pc, sq, ksq);
                    assert!(f < FEATURES);
                    assert_eq!(f / INPUTS, king_bucket(persp, ksq));
                    seen[f] = true;
                }
            }
        }
    }
    assert!(seen.iter().all(|&s| s), "every feature is reachable");
}

#[test]
fn feature_index_colour_symmetric() {
    for i in 0..12 {
        let pc = p(if i < 6 { W } else { B }, PieceKind::ALL[i % 6]);
        let flipped = p(pc.color().flip(), pc.kind());
        for sq in 0..64u8 {
            for ksq in 0..64u8 {
                assert_eq!(
                    feature_index(W, pc, sq, ksq),
                    feature_index(B, flipped, sq ^ 56, ksq ^ 56)
                );
            }
        }
    }
}

#[test]
fn refresh_rules() {
    // Castling refreshes exactly because the king changes bucket (and, queenside, mirror half).
    assert!(needs_refresh(W, 4, 6), "O-O (e1g1): bucket 3 → 1");
    assert!(
        needs_refresh(W, 4, 2),
        "O-O-O (e1c1): crosses and bucket 3 → 2"
    );
    assert!(needs_refresh(B, 60, 62), "O-O (e8g8) for Black");
    assert!(needs_refresh(B, 59, 60), "d8e8 crosses");
    assert!(needs_refresh(B, 60, 52), "e8e7: bucket 3 → 5");
    assert!(needs_refresh(W, 6, 7), "g1h1: bucket 1 → 0");
    assert!(
        !needs_refresh(W, 14, 15),
        "g2h2 stays in bucket 4 on the king side"
    );
    assert!(
        !needs_refresh(W, 34, 43),
        "c5d6 stays in bucket 7, queen side"
    );
    assert!(
        !needs_refresh(B, 26, 35),
        "c4d5 is Black's c5d4: bucket 7, queen side"
    );
    assert!(
        needs_refresh(B, 50, 42),
        "c7c6 is Black's c2c3: bucket 5 → 6"
    );
    for persp in [W, B] {
        for from in 0..64u8 {
            for to in 0..64u8 {
                let crosses = (from & 7 >= 4) != (to & 7 >= 4);
                let rebucket = king_bucket(persp, from) != king_bucket(persp, to);
                assert_eq!(needs_refresh(persp, from, to), crosses || rebucket);
            }
        }
    }
}

#[test]
fn a_refresh_is_needed_exactly_when_the_rows_change() {
    // A king move needs a refresh iff some piece's feature index changes with it.
    let pieces = startpos();
    for persp in [W, B] {
        for from in 0..64u8 {
            for to in 0..64u8 {
                let moved = pieces.iter().any(|&(pc, sq)| {
                    feature_index(persp, pc, sq, from) != feature_index(persp, pc, sq, to)
                });
                assert_eq!(
                    needs_refresh(persp, from, to),
                    moved,
                    "{persp:?} {from}→{to}"
                );
            }
        }
    }
}

#[test]
fn output_buckets() {
    assert_eq!(output_bucket(2), 0);
    assert_eq!(output_bucket(5), 0);
    assert_eq!(output_bucket(6), 1);
    assert_eq!(output_bucket(32), 7);
    assert_eq!(output_bucket(0), 0);
    assert_eq!(output_bucket(255), 7);
}

#[test]
fn encode_round_trips() {
    let bytes = random_bytes(7);
    let net = Network::from_bytes(&bytes).unwrap();
    let p = random_params(7);
    assert_eq!(net.ft_bias()[..], p.ft_b[..]);
    assert_eq!(
        net.ft_row(FEATURES - 1)[..],
        p.ft_w[(FEATURES - 1) * HIDDEN..]
    );
    assert_eq!(
        net.ft_row(INPUTS)[..],
        p.ft_w[INPUTS * HIDDEN..(INPUTS + 1) * HIDDEN]
    );
    let (us, them) = net.out_weights(OUTPUT_BUCKETS - 1);
    let last = &p.out_w[(OUTPUT_BUCKETS - 1) * 2 * HIDDEN..];
    assert_eq!(us[..], last[..HIDDEN]);
    assert_eq!(them[..], last[HIDDEN..]);
    assert_eq!(net.out_bias(3), p.out_b[3]);
}

#[test]
fn arch1_files_load_into_every_bucket() {
    let p = random_params_rows(31, INPUTS);
    let bytes = encode(&p.ft_w, &p.ft_b, &p.out_w, &p.out_b).unwrap();
    assert_eq!(bytes.len(), Network::ARCH1_FILE_SIZE);
    assert_eq!(bytes[8..12], 1u32.to_le_bytes(), "arch id 1");
    let net = Network::from_bytes(&bytes).unwrap();
    for bucket in 0..KING_BUCKETS {
        for f in [0, 1, 383, 384, INPUTS - 1] {
            assert_eq!(
                net.ft_row(bucket * INPUTS + f)[..],
                p.ft_w[f * HIDDEN..(f + 1) * HIDDEN]
            );
        }
    }
    let mut truncated = bytes.clone();
    truncated.pop();
    assert!(Network::from_bytes(&truncated).is_err());
}

/// An arch-1 net under this crate accumulates exactly what crate 0.1.0 did: 0.1.0's feature index
/// is today's modulo `INPUTS`, over a single bucket of rows.
#[test]
fn arch1_nets_evaluate_as_crate_0_1_0() {
    let p = random_params_rows(37, INPUTS);
    let net = Network::from_bytes(&encode(&p.ft_w, &p.ft_b, &p.out_w, &p.out_b).unwrap()).unwrap();
    let mut rng = Rng(41);
    for _ in 0..300 {
        let n = rng.below(31);
        let pos = random_position(&mut rng, n);
        for c in [W, B] {
            let k = king_square(&pos, c);
            let mut acc = Accumulator::default();
            acc.refresh(&net, c, &pos, k);
            let mut want: [i16; HIDDEN] = core::array::from_fn(|i| p.ft_b[i]);
            for &(pc, sq) in &pos {
                let f = feature_index(c, pc, sq, k) % INPUTS;
                for (w, &r) in want.iter_mut().zip(&p.ft_w[f * HIDDEN..(f + 1) * HIDDEN]) {
                    *w = w.wrapping_add(r);
                }
            }
            assert_eq!(acc.values(), &want);
        }
    }
}

#[test]
fn unaligned_input_loads() {
    let bytes = random_bytes(3);
    let mut shifted = vec![0u8; bytes.len() + 1];
    shifted[1..].copy_from_slice(&bytes);
    let a = Network::from_bytes(&bytes).unwrap();
    let b = Network::from_bytes(&shifted[1..]).unwrap();
    let pos = startpos();
    assert_eq!(eval_position(&a, &pos, W), eval_position(&b, &pos, W));
}

#[test]
fn every_truncation_is_an_error() {
    let bytes = random_bytes(5);
    for len in 0..bytes.len() {
        assert!(Network::from_bytes(&bytes[..len]).is_err(), "length {len}");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(matches!(
        Network::from_bytes(&longer),
        Err(Error::WrongLength { .. })
    ));
}

#[test]
fn corrupted_bytes_are_errors() {
    let bytes = random_bytes(9);
    let mut rng = Rng(0xdead_beef);
    // Every header byte, every trailer byte, then random positions in the payload.
    let positions: Vec<usize> = (0..16)
        .chain(bytes.len() - 8..bytes.len())
        .chain((0..300).map(|_| rng.below(bytes.len())))
        .collect();
    for pos in positions {
        let mut bad = bytes.clone();
        bad[pos] ^= 1 << rng.below(8);
        assert!(Network::from_bytes(&bad).is_err(), "flip at {pos}");
    }
}

#[test]
fn header_errors_are_specific() {
    let good = random_bytes(11);
    let with = |pos: usize, val: u32| {
        let mut b = good.clone();
        b[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
        b
    };
    assert_eq!(
        Network::from_bytes(b"VYN").unwrap_err(),
        Error::Truncated { len: 3 }
    );
    assert_eq!(
        Network::from_bytes(&with(0, 0)).unwrap_err(),
        Error::BadMagic
    );
    assert_eq!(
        Network::from_bytes(&with(4, 2)).unwrap_err(),
        Error::UnsupportedFormat { found: 2 }
    );
    assert_eq!(
        Network::from_bytes(&with(8, 9)).unwrap_err(),
        Error::UnsupportedArch { found: 9 }
    );
    // An arch-2 file labelled arch 1 has the wrong payload length for arch 1.
    assert!(matches!(
        Network::from_bytes(&with(8, 1)),
        Err(Error::WrongLength { .. })
    ));
    assert!(matches!(
        Network::from_bytes(&with(12, 1)),
        Err(Error::WrongLength { .. })
    ));
    assert!(matches!(
        Network::from_bytes(&with(100, 0)),
        Err(Error::ChecksumMismatch { .. })
    ));
}

#[test]
fn range_checks_reject_unsafe_nets() {
    let p = random_params(13);
    let mut ft_w = p.ft_w.clone();
    for f in 0..32 {
        ft_w[f * HIDDEN + 17] = 1100;
    }
    assert!(matches!(
        encode(&ft_w, &p.ft_b, &p.out_w, &p.out_b),
        Err(Error::AccumulatorOverflow { neuron: 17, .. })
    ));
    // The bound is per bucket: 32 large weights split over two buckets can't all be active at
    // once, so they pass when the rest of the column is small; all 32 in one bucket fail.
    let mut split = p.ft_w.clone();
    for f in 0..FEATURES {
        split[f * HIDDEN + 21] = 0;
    }
    for i in 0..32 {
        let f = if i < 16 { i } else { INPUTS + i };
        split[f * HIDDEN + 21] = 1500;
    }
    assert!(encode(&split, &p.ft_b, &p.out_w, &p.out_b).is_ok());
    for i in 16..32 {
        split[(INPUTS + i) * HIDDEN + 21] = 0;
        split[i * HIDDEN + 21] = 1500;
    }
    assert!(matches!(
        encode(&split, &p.ft_b, &p.out_w, &p.out_b),
        Err(Error::AccumulatorOverflow { neuron: 21, .. })
    ));
    let mut out_w = p.out_w.clone();
    out_w[HIDDEN + 5] = 129;
    assert_eq!(
        encode(&p.ft_w, &p.ft_b, &out_w, &p.out_b).unwrap_err(),
        Error::OutputWeightRange {
            bucket: 0,
            index: HIDDEN + 5,
            value: 129
        }
    );
    assert!(matches!(
        encode(&p.ft_w[1..], &p.ft_b, &p.out_w, &p.out_b),
        Err(Error::EncodeLength {
            what: "ft_weights",
            ..
        })
    ));
}

#[test]
fn active_kernels_match_scalar() {
    let mut rng = Rng(42);
    let arr = |rng: &mut Rng, lo: i64, hi: i64| -> [i16; HIDDEN] {
        core::array::from_fn(|_| rng.range(lo, hi) as i16)
    };
    for round in 0..200 {
        // Full-range values exercise wrapping; small ones the usual case.
        let (lo, hi) = if round % 2 == 0 {
            (-32768, 32767)
        } else {
            (-400, 400)
        };
        let src = arr(&mut rng, lo, hi);
        let rows: Vec<[i16; HIDDEN]> = (0..40).map(|_| arr(&mut rng, lo, hi)).collect();
        let na = rng.below(33);
        let ns = rng.below(33);
        let add: Vec<&[i16; HIDDEN]> = rows[..na].iter().collect();
        let sub: Vec<&[i16; HIDDEN]> = rows[na..na + ns.min(40 - na)].iter().collect();
        let mut want = [0; HIDDEN];
        let mut got = [0; HIDDEN];
        scalar::apply(&mut want, &src, &add, &sub);
        simd::apply(&mut got, &src, &add, &sub);
        assert_eq!(want, got, "apply, round {round}, path {}", simd::path());

        // The row counts a move's update fixes at compile time, against the slice form.
        let r = |i: usize| &rows[i];
        let mut fixed = [[0; HIDDEN]; 3];
        simd::apply(&mut fixed[0], &src, [r(0)], [r(1)]);
        simd::apply(&mut fixed[1], &src, [r(0)], [r(1), r(2)]);
        simd::apply(&mut fixed[2], &src, [r(0), r(1)], [r(2), r(3)]);
        for (got, (na, ns)) in fixed.iter().zip([(1, 1), (1, 2), (2, 2)]) {
            let add: Vec<&[i16; HIDDEN]> = rows[..na].iter().collect();
            let sub: Vec<&[i16; HIDDEN]> = rows[na..na + ns].iter().collect();
            scalar::apply(&mut want, &src, &add, &sub);
            assert_eq!(
                &want,
                got,
                "apply {na}+{ns}, round {round}, path {}",
                simd::path()
            );
        }

        let w = arr(&mut rng, lo, hi);
        assert_eq!(
            scalar::screlu_dot(&src, &w),
            simd::screlu_dot(&src, &w),
            "screlu_dot"
        );

        #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
        {
            let mut got2 = [0; HIDDEN];
            scalar::apply(&mut want, &src, &add, &sub);
            simd::avx2::apply(&mut got2, &src, &add, &sub);
            assert_eq!(want, got2, "avx2 apply");
            simd::avx2::apply(&mut got2, &src, [r(0), r(1)], [r(2), r(3)]);
            assert_eq!(fixed[2], got2, "avx2 apply 2+2");
            assert_eq!(
                scalar::screlu_dot(&src, &w),
                simd::avx2::screlu_dot(&src, &w)
            );
        }
    }
}

#[test]
fn update_equals_refresh() {
    let net = random_net(17);
    let mut rng = Rng(99);
    for _ in 0..300 {
        let before = {
            let n = rng.below(31);
            random_position(&mut rng, n)
        };
        // Remove some non-king pieces and add others on free squares: a generic "move".
        let mut after = before.clone();
        let mut removed = Vec::new();
        for _ in 0..rng.below(4) {
            if after.len() > 2 {
                let i = 2 + rng.below(after.len() - 2);
                removed.push(after.swap_remove(i));
            }
        }
        let mut added = Vec::new();
        for _ in 0..rng.below(4) {
            let sq = rng.below(64) as u8;
            if after.iter().all(|&(_, s)| s != sq) {
                let pc = p(
                    if rng.below(2) == 0 { W } else { B },
                    PieceKind::ALL[rng.below(5)],
                );
                after.push((pc, sq));
                added.push((pc, sq));
            }
        }
        for c in [W, B] {
            let k = king_square(&before, c);
            let mut parent = Accumulator::default();
            parent.refresh(&net, c, &before, k);
            let mut child = Accumulator::default();
            child.update_from(&parent, &net, c, &added, &removed, k);
            let mut fresh = Accumulator::default();
            fresh.refresh(&net, c, &after, k);
            assert_eq!(child, fresh);
        }
    }
}

#[test]
fn long_lists_are_batched() {
    let net = random_net(19);
    let mut rng = Rng(5);
    let k = 4;
    let many: Vec<(Piece, u8)> = (0..75)
        .map(|_| {
            (
                p(
                    if rng.below(2) == 0 { W } else { B },
                    PieceKind::ALL[rng.below(6)],
                ),
                rng.below(64) as u8,
            )
        })
        .collect();
    // refresh over 75 entries == bias + every row.
    let mut acc = Accumulator::default();
    acc.refresh(&net, W, &many, k);
    let mut want = *net.ft_bias();
    for &(pc, sq) in &many {
        let row = net.ft_row(feature_index(W, pc, sq, k));
        for (w, r) in want.iter_mut().zip(row) {
            *w = w.wrapping_add(*r);
        }
    }
    assert_eq!(acc.values(), &want);
    // Adding and removing the same 75 entries returns the parent exactly.
    let mut child = Accumulator::default();
    child.update_from(&acc, &net, W, &many, &many, k);
    assert_eq!(child, acc);
    // An empty board is just the bias.
    acc.refresh(&net, W, &[], k);
    assert_eq!(acc.values(), net.ft_bias());
}

#[test]
fn evaluation_is_colour_symmetric() {
    let net = random_net(23);
    let mut rng = Rng(77);
    let mut positions = vec![startpos()];
    positions.extend((0..500).map(|_| {
        let n = rng.below(31);
        random_position(&mut rng, n)
    }));
    for pos in &positions {
        let mirror = colour_flip(pos);
        for stm in [W, B] {
            assert_eq!(
                eval_position(&net, pos, stm),
                eval_position(&net, &mirror, stm.flip())
            );
        }
    }
}

#[test]
fn evaluate_matches_reference_formula() {
    let net = random_net(29);
    let pos = startpos();
    let mut us = Accumulator::default();
    let mut them = Accumulator::default();
    us.refresh(&net, W, &pos, 4);
    them.refresh(&net, B, &pos, 60);
    let bucket = output_bucket(32);
    let (wu, wt) = net.out_weights(bucket);
    let mut sum: i64 = 0;
    for (acc, w) in [(us.values(), wu), (them.values(), wt)] {
        for (&v, &w) in acc.iter().zip(w) {
            let c = i64::from(v.clamp(0, QA as i16));
            sum += c * c * i64::from(w);
        }
    }
    // With in-range weights nothing wraps, so plain i64 arithmetic must agree.
    let raw = sum / i64::from(QA) + i64::from(net.out_bias(bucket));
    let want = raw * i64::from(SCALE) / i64::from(QA * QB);
    assert_eq!(i64::from(evaluate(&net, &us, &them, 32)), want);
}
