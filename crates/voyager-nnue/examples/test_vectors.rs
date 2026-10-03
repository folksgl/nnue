//! Checks a net against its delivered test vectors using only the public API, the way an engine
//! integrates the crate.
//!
//! `cargo run --release --example test_vectors -- NET.vynn test_vectors.tsv`
//!
//! An engine would embed the net with `include_bytes!`; here it is read at runtime and leaked to
//! get the same `&'static [u8]`.

use std::process::ExitCode;

use voyager_nnue::{Accumulator, Color, Network, Piece, PieceKind, evaluate};

/// Piece placement and side to move from a FEN; squares a1 = 0 … h8 = 63.
fn parse_fen(fen: &str) -> Option<(Vec<(Piece, u8)>, Color)> {
    let mut fields = fen.split_whitespace();
    let placement = fields.next()?;
    let stm = match fields.next()? {
        "w" => Color::White,
        "b" => Color::Black,
        _ => return None,
    };
    let mut pieces = Vec::new();
    for (i, rank) in placement.split('/').enumerate() {
        let mut file = 0u8;
        for ch in rank.chars() {
            if let Some(skip) = ch.to_digit(10) {
                file += skip as u8;
                continue;
            }
            let color = if ch.is_ascii_uppercase() {
                Color::White
            } else {
                Color::Black
            };
            let kind = match ch.to_ascii_lowercase() {
                'p' => PieceKind::Pawn,
                'n' => PieceKind::Knight,
                'b' => PieceKind::Bishop,
                'r' => PieceKind::Rook,
                'q' => PieceKind::Queen,
                'k' => PieceKind::King,
                _ => return None,
            };
            pieces.push((Piece::new(color, kind), (7 - i as u8) * 8 + file));
            file += 1;
        }
    }
    Some((pieces, stm))
}

fn king(pieces: &[(Piece, u8)], color: Color) -> Option<u8> {
    let k = Piece::new(color, PieceKind::King);
    pieces.iter().find(|(p, _)| *p == k).map(|&(_, sq)| sq)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [net_path, vectors_path] = &args[..] else {
        eprintln!("usage: test_vectors NET.vynn test_vectors.tsv");
        return ExitCode::from(2);
    };
    let bytes: &'static [u8] = match std::fs::read(net_path) {
        Ok(b) => Box::leak(b.into_boxed_slice()),
        Err(e) => {
            eprintln!("{net_path}: {e}");
            return ExitCode::from(2);
        }
    };
    let net = match Network::from_bytes(bytes) {
        Ok(net) => net,
        Err(e) => {
            eprintln!("{net_path}: {e}");
            return ExitCode::from(2);
        }
    };
    let text = match std::fs::read_to_string(vectors_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{vectors_path}: {e}");
            return ExitCode::from(2);
        }
    };

    let (mut total, mut failed) = (0, 0);
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        total += 1;
        let fields: Vec<&str> = line.split('\t').collect();
        let parsed = fields.first().and_then(|fen| parse_fen(fen));
        let (Some((pieces, stm)), Some(Ok(want))) =
            (parsed, fields.get(2).map(|v| v.parse::<i32>()))
        else {
            eprintln!("bad line: {line}");
            failed += 1;
            continue;
        };
        let (Some(wk), Some(bk)) = (king(&pieces, Color::White), king(&pieces, Color::Black))
        else {
            eprintln!("missing king: {line}");
            failed += 1;
            continue;
        };
        let mut white = Accumulator::default();
        let mut black = Accumulator::default();
        white.refresh(&net, Color::White, &pieces, wk);
        black.refresh(&net, Color::Black, &pieces, bk);
        let (us, them) = if stm == Color::White {
            (&white, &black)
        } else {
            (&black, &white)
        };
        let got = evaluate(&net, us, them, pieces.len() as u8);
        if got != want {
            eprintln!("mismatch: {} → {got}, expected {want}", fields[0]);
            failed += 1;
        }
    }
    println!(
        "{total} vectors, {failed} failed (simd path {})",
        voyager_nnue::simd_path()
    );
    if failed == 0 && total > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
