//! `pgn`: self-play PGNs (OpenBench DATAGEN, COMPACT comments) → bulletformat training records.
//!
//! OpenBench's client writes each move as `SAN {score/depth}`, with no move numbers, where the
//! score is the mover's search score in pawns (`+0.31`, or `+M3` for a mate) and the depth its
//! depth. Book and unscored moves read `{book}` or `{unknown}` (`Client/pgn_util.py` at
//! `8b53673`). Games start from the `FEN` header (the engine's `genfens` openings), or from the
//! standard position without one.
//!
//! Each scored move yields the position before it, the score in centipawns from the side to
//! move's view, and the game's result from the same view. A position is dropped when its score
//! is missing or a mate, when |score| > [`MAX_CP`], when the side to move is in check, and when
//! the move played is a capture or a promotion: the score of a position whose best move wins or
//! changes material says little about a quiet evaluation. Unfinished games (`*`) are skipped.
//! Every `val_every`-th finished game goes to the holdout file instead of the training file.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, BufWriter},
};

use bulletformat::ChessBoard;
use cozy_chess::{Board, Color, Piece, util::parse_san_move};
use serde_json::json;

use crate::{data::write_boards, prep::record};

/// Positions scored beyond this many centipawns are dropped, as the curation pipeline drops
/// them (its `score_limit`).
pub const MAX_CP: i32 = 3000;

/// What one run read, kept and dropped.
#[derive(Debug, Default)]
pub struct Stats {
    pub games: u64,
    pub unfinished: u64,
    pub bad_games: u64,
    pub train_games: u64,
    pub val_games: u64,
    pub train: u64,
    pub val: u64,
    /// Dropped positions by reason.
    pub rejected: BTreeMap<&'static str, u64>,
    /// Kept positions by result from the side to move's view: loss, draw, win.
    pub results: [u64; 3],
    /// Kept positions by piece count, kings included.
    pub pieces: BTreeMap<u32, u64>,
}

impl Stats {
    pub fn report(&self) -> serde_json::Value {
        let finished = (self.train_games + self.val_games).max(1);
        json!({
            "games": {
                "read": self.games,
                "unfinished": self.unfinished,
                "bad": self.bad_games,
                "train": self.train_games,
                "val": self.val_games,
            },
            "positions": {
                "train": self.train,
                "val": self.val,
                "per_finished_game": (self.train + self.val) as f64 / finished as f64,
            },
            "rejected": self.rejected,
            "results_stm": { "loss": self.results[0], "draw": self.results[1], "win": self.results[2] },
            "pieces": self.pieces,
        })
    }
}

/// The score in centipawns from a COMPACT comment (`+0.31/12`, `-1.5/9, line=…`), or why
/// there is none: `no_score` (book, unknown, malformed) or `mate`.
fn score_cp(comment: &str) -> Result<i32, &'static str> {
    let first = comment.split([',', ' ']).next().unwrap_or("");
    let Some((score, depth)) = first.split_once('/') else {
        return Err("no_score");
    };
    if depth.parse::<u32>().is_err() {
        return Err("no_score");
    }
    if score.contains('M') {
        return Err("mate");
    }
    let pawns: f64 = score.parse().map_err(|_| "no_score")?;
    Ok((pawns * 100.0).round() as i32)
}

/// Splits movetext into moves, each with the comment that follows it. Move numbers, results
/// and NAGs are skipped.
fn moves(movetext: &str) -> Vec<(String, Option<String>)> {
    let mut out: Vec<(String, Option<String>)> = Vec::new();
    let mut chars = movetext.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == '{' {
            chars.next();
            let comment: String = chars.by_ref().take_while(|&c| c != '}').collect();
            if let Some(last) = out.last_mut()
                && last.1.is_none()
            {
                last.1 = Some(comment.trim().to_string());
            }
        } else {
            let mut token = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() || c == '{' {
                    break;
                }
                token.push(c);
                chars.next();
            }
            let number = token
                .trim_end_matches('.')
                .chars()
                .all(|c| c.is_ascii_digit());
            let result = matches!(token.as_str(), "1-0" | "0-1" | "1/2-1/2" | "*");
            if !number && !result && !token.starts_with('$') {
                out.push((token, None));
            }
        }
    }
    out
}

/// The score to keep the position before `mv` with, or why it is dropped.
fn reject(board: &Board, mv: cozy_chess::Move, comment: Option<&str>) -> Result<i32, &'static str> {
    let cp = score_cp(comment.unwrap_or(""))?;
    if cp.abs() > MAX_CP {
        return Err("too_large");
    }
    if !board.checkers().is_empty() {
        return Err("in_check");
    }
    let them = board.colors(!board.side_to_move());
    let en_passant = board.piece_on(mv.from) == Some(Piece::Pawn)
        && mv.from.file() != mv.to.file()
        && !board.occupied().has(mv.to);
    if them.has(mv.to) || en_passant {
        return Err("capture");
    }
    if mv.promotion.is_some() {
        return Err("promotion");
    }
    Ok(cp)
}

/// One game's records, or why the game is skipped whole (`unfinished`, `bad_fen`, `bad_move`).
fn game_records(
    headers: &BTreeMap<String, String>,
    movetext: &str,
    stats: &mut Stats,
) -> Result<Vec<ChessBoard>, &'static str> {
    let white_result: i8 = match headers.get("Result").map(String::as_str) {
        Some("1-0") => 1,
        Some("0-1") => -1,
        Some("1/2-1/2") => 0,
        _ => return Err("unfinished"),
    };
    let mut board = match headers.get("FEN") {
        Some(fen) => Board::from_fen(fen, false).map_err(|_| "bad_fen")?,
        None => Board::default(),
    };
    let mut kept = Vec::new();
    let mut rejected: Vec<&'static str> = Vec::new();
    for (san, comment) in moves(movetext) {
        let mv = parse_san_move(&board, &san).map_err(|_| "bad_move")?;
        match reject(&board, mv, comment.as_deref()) {
            Ok(cp) => {
                let stm_result = if board.side_to_move() == Color::White {
                    white_result
                } else {
                    -white_result
                };
                let cp = i16::try_from(cp).map_err(|_| "bad_score")?;
                let rec = record(&board.to_string(), cp, stm_result).map_err(|_| "bad_record")?;
                kept.push(rec);
            }
            Err(reason) => rejected.push(reason),
        }
        board.try_play(mv).map_err(|_| "bad_move")?;
    }
    for reason in rejected {
        *stats.rejected.entry(reason).or_default() += 1;
    }
    Ok(kept)
}

/// Reads PGN games from `input` and hands each kept record to `sink` with whether it belongs
/// to the holdout.
pub fn run(
    input: impl BufRead,
    val_every: u64,
    mut sink: impl FnMut(bool, &ChessBoard) -> io::Result<()>,
) -> io::Result<Stats> {
    let mut stats = Stats::default();
    let mut headers = BTreeMap::new();
    let mut movetext = String::new();
    let mut finish = |headers: &mut BTreeMap<String, String>,
                      movetext: &mut String,
                      stats: &mut Stats|
     -> io::Result<()> {
        if headers.is_empty() && movetext.trim().is_empty() {
            return Ok(());
        }
        stats.games += 1;
        match game_records(headers, movetext, stats) {
            Ok(records) => {
                let finished = stats.train_games + stats.val_games + 1;
                let val = val_every > 0 && finished.is_multiple_of(val_every);
                if val {
                    stats.val_games += 1;
                } else {
                    stats.train_games += 1;
                }
                for rec in &records {
                    sink(val, rec)?;
                    stats.results[usize::from(rec.result)] += 1;
                    *stats.pieces.entry(rec.occ.count_ones()).or_default() += 1;
                    if val {
                        stats.val += 1;
                    } else {
                        stats.train += 1;
                    }
                }
            }
            Err("unfinished") => stats.unfinished += 1,
            Err(reason) => {
                stats.bad_games += 1;
                *stats.rejected.entry(reason).or_default() += 1;
            }
        }
        headers.clear();
        movetext.clear();
        Ok(())
    };
    for line in input.lines() {
        let line = line?;
        let line = line.trim();
        if let Some(header) = line.strip_prefix('[') {
            if !movetext.trim().is_empty() {
                finish(&mut headers, &mut movetext, &mut stats)?;
            }
            if let Some((key, value)) = header.split_once(' ') {
                let value = value.trim_end_matches(']').trim().trim_matches('"');
                headers.insert(key.to_string(), value.to_string());
            }
        } else if !line.is_empty() {
            movetext.push(' ');
            movetext.push_str(line);
        }
    }
    finish(&mut headers, &mut movetext, &mut stats)?;
    Ok(stats)
}

/// `pgn OUT.bin [--val VAL.bin] [--val-every N] [--report REPORT.json] < games.pgn`.
pub fn convert(
    out: &str,
    val: Option<&str>,
    val_every: u64,
    report: Option<&str>,
) -> io::Result<()> {
    let mut train = BufWriter::with_capacity(1 << 20, File::create(out)?);
    let mut holdout = match val {
        Some(path) => Some(BufWriter::with_capacity(1 << 20, File::create(path)?)),
        None => None,
    };
    let stdin = io::stdin().lock();
    let stats = run(
        stdin,
        if holdout.is_some() { val_every } else { 0 },
        |is_val, rec| match (is_val, holdout.as_mut()) {
            (true, Some(w)) => write_boards(w, std::slice::from_ref(rec)),
            _ => write_boards(&mut train, std::slice::from_ref(rec)),
        },
    )?;
    io::Write::flush(&mut train)?;
    if let Some(w) = holdout.as_mut() {
        io::Write::flush(w)?;
    }
    let text = serde_json::to_string_pretty(&stats.report()).map_err(io::Error::other)?;
    println!("{text}");
    if let Some(path) = report {
        std::fs::write(path, text + "\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAMES: &str = r#"[Event "t"]
[White "Voyager"]
[Black "Voyager"]
[Result "1-0"]

e4 {+0.30/10} d5 {-0.25/9} exd5 {+0.40/10} Qxd5 {-0.35/9} Bb5+ {+0.50/10} c6 {-0.45/9}
Nc3 {+M3/12} Qd8 {-35.00/9} d4 {book} Nf6 {unknown} Bd2 {+0.60/12, line=d2} 1-0

[Event "t"]
[Result "*"]

e4 {+0.30/10} *

[Event "t"]
[Result "1-0"]
[FEN "8/P6k/8/8/8/8/8/K7 w - - 0 1"]
[SetUp "1"]

a8=Q {+9.00/10} Kg6 {-9.10/12} 1-0
"#;

    fn convert_text(text: &str, val_every: u64) -> (Vec<(bool, ChessBoard)>, Stats) {
        let mut out = Vec::new();
        let stats = run(text.as_bytes(), val_every, |val, rec| {
            out.push((val, *rec));
            Ok(())
        })
        .unwrap();
        (out, stats)
    }

    #[test]
    fn comments_give_the_movers_score_in_centipawns() {
        for (comment, want) in [
            ("+0.31/12", Ok(31)),
            ("-1.5/3", Ok(-150)),
            ("0.00/1", Ok(0)),
            ("+0.31/12, line=e2e4", Ok(31)),
            ("+M3/5", Err("mate")),
            ("-M1/2", Err("mate")),
            ("book", Err("no_score")),
            ("unknown", Err("no_score")),
            ("", Err("no_score")),
        ] {
            assert_eq!(score_cp(comment), want, "{comment}");
        }
    }

    #[test]
    fn quiet_scored_positions_are_kept_from_the_side_to_moves_view() {
        let (out, stats) = convert_text(GAMES, 0);
        // (score, result) stm-relative; bulletformat stores result 0 / 1 / 2 = loss / draw / win.
        let got: Vec<(i16, u8)> = out.iter().map(|(_, b)| (b.score, b.result)).collect();
        // e4 (White, won), d5 (Black, lost), Bb5+ (White), Bd2 (White), then Kg6 (Black, lost)
        // after the promotion.
        assert_eq!(got, [(30, 2), (-25, 0), (50, 2), (60, 2), (-910, 0)]);
        assert_eq!((stats.games, stats.unfinished, stats.bad_games), (3, 1, 0));
        let r = |k| stats.rejected.get(k).copied().unwrap_or(0);
        assert_eq!(
            (
                r("capture"),
                r("in_check"),
                r("mate"),
                r("too_large"),
                r("no_score"),
                r("promotion")
            ),
            (2, 1, 1, 1, 2, 1)
        );
        assert_eq!(stats.results, [2, 0, 3]);
        // The second record is the position after 1. e4, Black to move.
        let black = crate::data::Position::from_board(&out[1].1).colour_flipped();
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let want = crate::data::Position::from_cozy(&fen.parse().unwrap());
        let sort = |mut p: Vec<(voyager_nnue::Piece, u8)>| {
            p.sort_by_key(|&(pc, sq)| (sq, pc.color() as u8, pc.kind() as u8));
            p
        };
        assert_eq!(sort(black.pieces), sort(want.pieces));
    }

    #[test]
    fn every_nth_finished_game_goes_to_the_holdout() {
        let (out, stats) = convert_text(GAMES, 2);
        // Finished games are the first and third: the second finished one is the holdout.
        assert_eq!((stats.train_games, stats.val_games), (1, 1));
        let val: Vec<i16> = out
            .iter()
            .filter(|(v, _)| *v)
            .map(|(_, b)| b.score)
            .collect();
        assert_eq!(val, [-910]);
    }

    #[test]
    fn an_illegal_move_drops_its_game() {
        let (out, stats) = convert_text("[Result \"1-0\"]\n\ne4 {+0.1/1} e4 {+0.1/1} 1-0\n", 0);
        assert!(out.is_empty());
        assert_eq!(stats.bad_games, 1);
    }
}
