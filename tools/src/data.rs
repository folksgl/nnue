//! Position plumbing shared by the tools: bulletformat `ChessBoard` records (bullet's training
//! format, 32 bytes, side-to-move relative) and piece lists in voyager-nnue's encoding.

use std::io::{self, Read, Write};

use bulletformat::ChessBoard;
use voyager_nnue::{Accumulator, Color, Network, Piece, PieceKind, evaluate};

pub const RECORD: usize = 32;

/// A position as Voyager would hand it to the crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    pub pieces: Vec<(Piece, u8)>,
    pub stm: Color,
}

impl Position {
    pub fn king(&self, color: Color) -> u8 {
        let king = Piece::new(color, PieceKind::King);
        self.pieces
            .iter()
            .find(|(p, _)| *p == king)
            .map_or(0, |&(_, sq)| sq)
    }

    /// Ranks flipped, colours swapped, side to move swapped.
    pub fn colour_flipped(&self) -> Position {
        Position {
            pieces: self
                .pieces
                .iter()
                .map(|&(p, sq)| (Piece::new(p.color().flip(), p.kind()), sq ^ 56))
                .collect(),
            stm: self.stm.flip(),
        }
    }

    /// Refresh both perspectives and evaluate (centipawns, side to move).
    pub fn evaluate(&self, net: &Network) -> i32 {
        let mut acc = [Accumulator::default(), Accumulator::default()];
        for c in [Color::White, Color::Black] {
            acc[c as usize].refresh(net, c, &self.pieces, self.king(c));
        }
        let (us, them) = (&acc[self.stm as usize], &acc[self.stm.flip() as usize]);
        evaluate(net, us, them, self.pieces.len() as u8)
    }

    pub fn from_cozy(board: &cozy_chess::Board) -> Position {
        let mut pieces = Vec::with_capacity(32);
        for (ci, &color) in [cozy_chess::Color::White, cozy_chess::Color::Black]
            .iter()
            .enumerate()
        {
            for (ki, &kind) in cozy_chess::Piece::ALL.iter().enumerate() {
                for sq in board.colored_pieces(color, kind) {
                    let c = if ci == 0 { Color::White } else { Color::Black };
                    pieces.push((Piece::new(c, PieceKind::ALL[ki]), sq as u8));
                }
            }
        }
        let stm = match board.side_to_move() {
            cozy_chess::Color::White => Color::White,
            cozy_chess::Color::Black => Color::Black,
        };
        Position { pieces, stm }
    }

    /// A bulletformat board is stored from the side to move's view, so it maps to a position with
    /// White to move. By colour symmetry that position evaluates exactly like the original.
    pub fn from_board(b: &ChessBoard) -> Position {
        let pieces = b
            .into_iter()
            .map(|(pc, sq)| {
                let color = if pc & 8 == 0 {
                    Color::White
                } else {
                    Color::Black
                };
                (Piece::new(color, PieceKind::ALL[usize::from(pc & 7)]), sq)
            })
            .collect();
        Position {
            pieces,
            stm: Color::White,
        }
    }
}

pub fn encode_board(b: &ChessBoard) -> [u8; RECORD] {
    let mut out = [0u8; RECORD];
    out[..8].copy_from_slice(&b.occ.to_le_bytes());
    out[8..24].copy_from_slice(&b.pcs);
    out[24..26].copy_from_slice(&b.score.to_le_bytes());
    out[26] = b.result;
    out[27] = b.ksq;
    out[28] = b.opp_ksq;
    out[29..32].copy_from_slice(&b.extra);
    out
}

pub fn decode_board(r: &[u8; RECORD]) -> ChessBoard {
    let mut pcs = [0u8; 16];
    pcs.copy_from_slice(&r[8..24]);
    ChessBoard {
        occ: u64::from_le_bytes(r[..8].try_into().expect("8 bytes")),
        pcs,
        score: i16::from_le_bytes([r[24], r[25]]),
        result: r[26],
        ksq: r[27],
        opp_ksq: r[28],
        extra: [r[29], r[30], r[31]],
    }
}

/// Reads up to `limit` records (all if `None`).
pub fn read_boards(mut r: impl Read, limit: Option<usize>) -> io::Result<Vec<ChessBoard>> {
    let mut out = Vec::new();
    let mut buf = [0u8; RECORD];
    while limit.is_none_or(|l| out.len() < l) {
        match r.read_exact(&mut buf) {
            Ok(()) => out.push(decode_board(&buf)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

pub fn write_boards(mut w: impl Write, boards: &[ChessBoard]) -> io::Result<()> {
    for b in boards {
        w.write_all(&encode_board(b))?;
    }
    Ok(())
}

/// Deterministic xorshift64* generator for sampling and shuffling.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bulletformat::BulletFormat;

    #[test]
    fn record_layout_matches_bulletformat() {
        let b: ChessBoard = "r3k2r/pp3ppp/8/8/3pP3/8/PPP2PPP/R3K2R b KQkq e3 0 1 | 37 | 0.0"
            .parse()
            .unwrap();
        let path =
            std::env::temp_dir().join(format!("voyager-nnue-record-{}.bin", std::process::id()));
        {
            let mut w = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
            BulletFormat::write_to_bin(&mut w, &[b]).unwrap();
        }
        let theirs = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(theirs, encode_board(&b));
        assert_eq!(decode_board(&encode_board(&b)), b);
        // Black to move: stored score and result are from Black's view.
        assert_eq!((b.score, b.result), (-37, 2));
    }

    #[test]
    fn board_position_evaluates_like_the_fen() {
        let fen = "r3k2r/pp3ppp/8/8/3pP3/8/PPP2PPP/R3K2R b KQkq e3 0 1";
        let b: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
        let from_board = Position::from_board(&b);
        let from_fen = Position::from_cozy(&fen.parse().unwrap());
        let mut a = from_board.colour_flipped().pieces;
        let mut c = from_fen.pieces.clone();
        a.sort_by_key(|&(p, s)| (s, p.color() as u8, p.kind() as u8));
        c.sort_by_key(|&(p, s)| (s, p.color() as u8, p.kind() as u8));
        assert_eq!(
            a, c,
            "the stm-relative board is the colour flip of a Black-to-move FEN"
        );
    }
}
