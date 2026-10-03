//! `check`: the integration checks Voyager relies on, run against a real net file.
//!
//! - Incremental == refresh along random legal games, with a small adapter that does what Voyager
//!   does: turn each move into added/removed piece lists, ask `needs_refresh`, then update or
//!   refresh.
//! - Colour symmetry: every position and its colour flip evaluate identically.
//! - Output range: how often the eval would hit Voyager's ±31,487 clamp.

use std::{fs::File, io, io::BufReader};

use cozy_chess::{Board, Move, Piece as CozyPiece};
use voyager_nnue::{Accumulator, Color, Network, Piece, needs_refresh};

use crate::data::{Position, Rng, read_boards};

pub struct CheckArgs<'a> {
    pub net: &'a str,
    pub val: Option<&'a str>,
    pub games: usize,
    pub plies: usize,
    pub symmetry: usize,
    pub seed: u64,
}

#[derive(Default)]
struct Stats {
    plies: u64,
    updates: u64,
    refreshes: u64,
    castles: u64,
    en_passant: u64,
    promotions: u64,
    capture_promotions: u64,
    max_added: usize,
    max_removed: usize,
    symmetric: u64,
    mismatches: u64,
    asymmetric: u64,
    clamped: u64,
}

/// Moves the walk prefers when available, so rare move kinds get exercised.
fn is_special(board: &Board, mv: Move) -> bool {
    let piece = board.piece_on(mv.from);
    let castle = piece == Some(CozyPiece::King) && board.color_on(mv.to) == board.color_on(mv.from);
    let ep = piece == Some(CozyPiece::Pawn)
        && mv.from.file() != mv.to.file()
        && board.piece_on(mv.to).is_none();
    castle || ep || mv.promotion.is_some()
}

type Pieces = Vec<(Piece, u8)>;

fn diff(before: &[(Piece, u8)], after: &[(Piece, u8)]) -> (Pieces, Pieces) {
    let added = after
        .iter()
        .filter(|x| !before.contains(x))
        .copied()
        .collect();
    let removed = before
        .iter()
        .filter(|x| !after.contains(x))
        .copied()
        .collect();
    (added, removed)
}

fn check_symmetry(net: &Network, pos: &Position, stats: &mut Stats) {
    let a = pos.evaluate(net);
    let b = pos.colour_flipped().evaluate(net);
    stats.symmetric += 1;
    if a != b {
        stats.asymmetric += 1;
        if stats.asymmetric <= 5 {
            eprintln!("asymmetric: {a} vs {b} for {pos:?}");
        }
    }
    if a.abs() > 31_487 {
        stats.clamped += 1;
    }
}

pub fn run(args: &CheckArgs) -> io::Result<(bool, serde_json::Value)> {
    let net = Network::from_bytes(&std::fs::read(args.net)?).map_err(io::Error::other)?;
    let mut rng = Rng(args.seed | 1);
    let mut s = Stats::default();

    for _ in 0..args.games {
        let mut board = Board::default();
        let mut pos = Position::from_cozy(&board);
        let mut acc = [Accumulator::default(), Accumulator::default()];
        for c in [Color::White, Color::Black] {
            acc[c as usize].refresh(&net, c, &pos.pieces, pos.king(c));
        }
        for _ in 0..args.plies {
            let mut moves = Vec::new();
            board.generate_moves(|pm| {
                moves.extend(pm);
                false
            });
            if moves.is_empty() {
                break;
            }
            let special: Vec<Move> = moves
                .iter()
                .copied()
                .filter(|&m| is_special(&board, m))
                .collect();
            let mv = if !special.is_empty() && rng.below(2) == 0 {
                special[rng.below(special.len())]
            } else {
                moves[rng.below(moves.len())]
            };
            let capture = board
                .color_on(mv.to)
                .is_some_and(|c| c != board.side_to_move());
            if is_special(&board, mv) {
                if mv.promotion.is_some() {
                    s.promotions += 1;
                    s.capture_promotions += u64::from(capture);
                } else if board.piece_on(mv.from) == Some(CozyPiece::King) {
                    s.castles += 1;
                } else {
                    s.en_passant += 1;
                }
            }
            board.play_unchecked(mv);
            let next = Position::from_cozy(&board);
            let (added, removed) = diff(&pos.pieces, &next.pieces);
            s.max_added = s.max_added.max(added.len());
            s.max_removed = s.max_removed.max(removed.len());

            for c in [Color::White, Color::Black] {
                let (from, to) = (pos.king(c), next.king(c));
                let mut child = Accumulator::default();
                if from != to && needs_refresh(c, from, to) {
                    child.refresh(&net, c, &next.pieces, to);
                    s.refreshes += 1;
                } else {
                    child.update_from(&acc[c as usize], &net, c, &added, &removed, to);
                    s.updates += 1;
                }
                let mut fresh = Accumulator::default();
                fresh.refresh(&net, c, &next.pieces, to);
                if child != fresh {
                    s.mismatches += 1;
                    if s.mismatches <= 5 {
                        eprintln!("update != refresh for {c:?} after {mv} in {board}");
                    }
                }
                acc[c as usize] = child;
            }
            check_symmetry(&net, &next, &mut s);
            s.plies += 1;
            pos = next;
        }
    }

    let mut val_positions = 0;
    if let Some(val) = args.val {
        let boards = read_boards(BufReader::new(File::open(val)?), Some(args.symmetry))?;
        val_positions = boards.len();
        for b in &boards {
            check_symmetry(&net, &Position::from_board(b), &mut s);
        }
    }

    println!(
        "net {}  (simd path {})",
        args.net,
        voyager_nnue::simd_path()
    );
    println!(
        "walks: {} games, {} plies; {} updates, {} refreshes",
        args.games, s.plies, s.updates, s.refreshes
    );
    println!(
        "  castles {}, en passant {}, promotions {} ({} with capture); max added {} / removed {}",
        s.castles, s.en_passant, s.promotions, s.capture_promotions, s.max_added, s.max_removed
    );
    println!("  incremental != refresh: {}", s.mismatches);
    println!(
        "symmetry: {} positions ({} walk + {val_positions} val), asymmetric {}",
        s.symmetric, s.plies, s.asymmetric
    );
    println!("|eval| > 31487: {} of {}", s.clamped, s.symmetric);
    let pass = s.mismatches == 0
        && s.asymmetric == 0
        && s.max_added <= 2
        && s.max_removed <= 2
        && (args.games == 0 || (s.castles > 0 && s.en_passant > 0 && s.promotions > 0));
    println!("check: {}", if pass { "PASS" } else { "FAIL" });
    let report = serde_json::json!({
        "simd_path": voyager_nnue::simd_path(),
        "games": args.games, "plies": s.plies, "seed": args.seed,
        "updates": s.updates, "refreshes": s.refreshes,
        "castles": s.castles, "en_passant": s.en_passant, "promotions": s.promotions,
        "capture_promotions": s.capture_promotions,
        "max_added": s.max_added, "max_removed": s.max_removed,
        "incremental_vs_refresh_mismatches": s.mismatches,
        "symmetry_positions": s.symmetric, "symmetry_val_positions": val_positions,
        "asymmetric": s.asymmetric, "above_31487": s.clamped, "pass": pass,
    });
    Ok((pass, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use voyager_nnue::PieceKind;

    #[test]
    fn castling_diff_is_two_and_two() {
        let mut board: Board = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1".parse().unwrap();
        let before = Position::from_cozy(&board);
        board.play_unchecked("e1h1".parse().unwrap()); // cozy-chess: king takes own rook = O-O
        let after = Position::from_cozy(&board);
        let (added, removed) = diff(&before.pieces, &after.pieces);
        let k = Piece::new(Color::White, PieceKind::King);
        let r = Piece::new(Color::White, PieceKind::Rook);
        assert!(removed.contains(&(k, 4)) && removed.contains(&(r, 7)));
        assert!(added.contains(&(k, 6)) && added.contains(&(r, 5)));
        assert_eq!((added.len(), removed.len()), (2, 2));
    }
}
