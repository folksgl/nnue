//! Training-data preparation: `convert` (binpack dump → bulletformat), `shuffle`, `fit-k`.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Write},
};

use bulletformat::ChessBoard;

use crate::data::{RECORD, Rng, read_boards, write_boards};

/// `convert OUT.bin < dump.tsv`: reads `binpack_tool dump` rows (`fen \t move \t score \t ply \t
/// result`, score and result from the side to move's view) and writes bulletformat records.
/// Every row is checked: the stored stm-relative score and result must equal the input's.
pub fn convert(out: &str) -> io::Result<()> {
    let stdin = io::stdin().lock();
    let mut w = BufWriter::with_capacity(1 << 20, File::create(out)?);
    let mut batch = Vec::with_capacity(16_384);
    let (mut rows, mut wdl) = (0u64, [0u64; 3]);
    let mut line = String::new();
    let mut r = BufReader::with_capacity(1 << 20, stdin);
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        rows += 1;
        let bad = |what: &str| io::Error::other(format!("row {rows}: {what}: {}", line.trim_end()));
        let mut f = line.trim_end().split('\t');
        let (Some(fen), Some(_mv), Some(score), Some(_ply), Some(result), None) =
            (f.next(), f.next(), f.next(), f.next(), f.next(), f.next())
        else {
            return Err(bad("expected 5 tab-separated fields"));
        };
        let score: i16 = score.parse().map_err(|_| bad("score"))?;
        let result: i8 = result.parse().map_err(|_| bad("result"))?;
        if !(-1..=1).contains(&result) {
            return Err(bad("result outside -1..=1"));
        }
        let white = match fen.split_whitespace().nth(1) {
            Some("w") => true,
            Some("b") => false,
            _ => return Err(bad("side to move")),
        };
        // bulletformat's text form is White-relative: score in cp, result 1.0 / 0.5 / 0.0.
        let (ws, wr) = if white {
            (score, result)
        } else {
            (-score, -result)
        };
        let text = format!(
            "{fen} | {ws} | {}",
            ["0.0", "0.5", "1.0"][(wr + 1) as usize]
        );
        let board: ChessBoard = text.parse().map_err(|e: String| bad(&e))?;
        if board.score != score || i16::from(board.result) != i16::from(result) + 1 {
            return Err(bad("stored score/result disagree with the input"));
        }
        wdl[usize::from(board.result)] += 1;
        batch.push(board);
        if batch.len() == batch.capacity() {
            write_boards(&mut w, &batch)?;
            batch.clear();
        }
    }
    write_boards(&mut w, &batch)?;
    w.flush()?;
    println!(
        "converted {rows} rows → {out} (stm-relative: {} losses, {} draws, {} wins)",
        wdl[0], wdl[1], wdl[2]
    );
    Ok(())
}

/// `shuffle IN OUT SEED`: full Fisher–Yates shuffle in memory.
pub fn shuffle(input: &str, out: &str, seed: u64) -> io::Result<()> {
    let bytes = std::fs::read(input)?;
    if bytes.len() % RECORD != 0 {
        return Err(io::Error::other(format!(
            "{input}: not a whole number of records"
        )));
    }
    let mut recs: Vec<[u8; RECORD]> = bytes.as_chunks::<RECORD>().0.to_vec();
    drop(bytes);
    let mut rng = Rng(seed | 1);
    for i in (1..recs.len()).rev() {
        recs.swap(i, rng.below(i + 1));
    }
    let mut w = BufWriter::with_capacity(1 << 20, File::create(out)?);
    for r in &recs {
        w.write_all(r)?;
    }
    w.flush()?;
    println!("shuffled {} records → {out} (seed {seed})", recs.len());
    Ok(())
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Mean squared error of `sigmoid(score / k)` against the game result.
fn result_mse(samples: &[(f64, f64)], k: f64) -> f64 {
    samples
        .iter()
        .map(|&(s, r)| (sigmoid(s / k) - r).powi(2))
        .sum::<f64>()
        / samples.len() as f64
}

/// `fit-k FILE [LIMIT]`: the K for which `sigmoid(score / K)` best predicts the game result.
pub fn fit_k(path: &str, limit: usize) -> io::Result<()> {
    let boards = read_boards(BufReader::new(File::open(path)?), Some(limit))?;
    let samples: Vec<(f64, f64)> = boards
        .iter()
        .map(|b| (f64::from(b.score), f64::from(b.result) / 2.0))
        .collect();
    // Golden-section search; the MSE is unimodal in K over this range.
    let (mut lo, mut hi) = (20.0f64, 3000.0f64);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    while hi - lo > 0.01 {
        let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if result_mse(&samples, a) < result_mse(&samples, b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let k = (lo + hi) / 2.0;
    println!("samples {}", samples.len());
    println!("best K {k:.1}  mse {:.6}", result_mse(&samples, k));
    for probe in [200.0, 300.0, 400.0] {
        println!("K {probe:>5.0}      mse {:.6}", result_mse(&samples, probe));
    }
    Ok(())
}
