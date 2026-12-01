//! Training-data preparation: `convert` (binpack dump → bulletformat), `shuffle`, `fit-k`.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

use bulletformat::ChessBoard;

use crate::data::{RECORD, Rng, read_boards, write_boards};

/// One training record from a FEN and its score and result, both from the side to move's view
/// (result −1 / 0 / +1). The record is checked: its stored stm-relative score and result must
/// equal the input's. Shared by `convert` and `pgn`.
pub fn record(fen: &str, score: i16, result: i8) -> Result<ChessBoard, String> {
    if !(-1..=1).contains(&result) {
        return Err("result outside -1..=1".into());
    }
    let white = match fen.split_whitespace().nth(1) {
        Some("w") => true,
        Some("b") => false,
        _ => return Err("side to move".into()),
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
    let board: ChessBoard = text.parse()?;
    if board.score != score || i16::from(board.result) != i16::from(result) + 1 {
        return Err("stored score/result disagree with the input".into());
    }
    Ok(board)
}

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
        let board = record(fen, score, result).map_err(|e| bad(&e))?;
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

/// `shuffle`'s default memory budget: 6 GiB, about a quarter of the training machine's RAM.
pub const SHUFFLE_BUDGET: u64 = 6 << 30;

/// The bucket-assignment stream is separate from the shuffle stream, so that inputs that fit in
/// memory get exactly the permutation the original in-memory shuffle gave.
const ASSIGN_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

fn fisher_yates(recs: &mut [[u8; RECORD]], rng: &mut Rng) {
    for i in (1..recs.len()).rev() {
        recs.swap(i, rng.below(i + 1));
    }
}

/// Reads exactly `n` records from `r`.
fn read_records(r: &mut impl Read, n: u64) -> io::Result<Vec<[u8; RECORD]>> {
    let n = usize::try_from(n).map_err(io::Error::other)?;
    let mut recs = vec![[0u8; RECORD]; n];
    r.read_exact(recs.as_flattened_mut())?;
    Ok(recs)
}

/// `shuffle OUT SEED IN...`: a uniformly random permutation of every record of the inputs, in
/// bounded memory.
///
/// Inputs that together fit in `budget` bytes are read once and Fisher–Yates shuffled in memory.
/// For a single input that is the same permutation, for the same seed, as the original two-copy
/// shuffle, so `data/train.bin` stays reproducible from its seed. Larger inputs go through `B`
/// bucket files in a directory under `scratch`: pass 1 sends each record to a uniformly random
/// bucket, pass 2 reads one bucket at a time, shuffles it and appends it to the output. A random
/// assignment followed by a uniform shuffle of each bucket is a uniform permutation of the whole.
/// Peak memory is one bucket, about 0.8 × `budget`; disk is the output plus the buckets, about
/// twice the output, until pass 2 has consumed them.
pub fn shuffle(
    inputs: &[&str],
    out: &str,
    seed: u64,
    budget: u64,
    scratch: &str,
) -> io::Result<()> {
    let mut counts = Vec::with_capacity(inputs.len());
    for input in inputs {
        let len = std::fs::metadata(input)?.len();
        if len % RECORD as u64 != 0 {
            return Err(io::Error::other(format!(
                "{input}: not a whole number of records"
            )));
        }
        counts.push(len / RECORD as u64);
    }
    if let Ok(o) = std::fs::canonicalize(out) {
        for input in inputs {
            if std::fs::canonicalize(input)? == o {
                return Err(io::Error::other(format!("{out} is also an input")));
            }
        }
    }
    let total: u64 = counts.iter().sum();
    let bytes = total * RECORD as u64;
    let buckets = if bytes <= budget {
        1
    } else {
        (bytes * 5).div_ceil(budget.max(1) * 4)
    };
    let mut rng = Rng(seed | 1);
    let mut w = BufWriter::with_capacity(1 << 20, File::create(out)?);
    let written = if buckets == 1 {
        let mut recs = Vec::with_capacity(usize::try_from(total).map_err(io::Error::other)?);
        for (input, &n) in inputs.iter().zip(&counts) {
            recs.extend(read_records(&mut File::open(input)?, n)?);
        }
        fisher_yates(&mut recs, &mut rng);
        w.write_all(recs.as_flattened())?;
        recs.len() as u64
    } else {
        shuffle_buckets(inputs, &counts, buckets, seed, &mut rng, scratch, &mut w)?
    };
    w.flush()?;
    if written != total {
        return Err(io::Error::other(format!(
            "wrote {written} records, expected {total}"
        )));
    }
    for (input, n) in inputs.iter().zip(&counts) {
        println!("  {n:>13} records from {input}");
    }
    println!("shuffled {total} records → {out} (seed {seed}, {buckets} bucket(s))");
    Ok(())
}

/// `shuffle`'s two passes over bucket files, for inputs larger than the memory budget.
fn shuffle_buckets(
    inputs: &[&str],
    counts: &[u64],
    buckets: u64,
    seed: u64,
    rng: &mut Rng,
    scratch: &str,
    w: &mut impl Write,
) -> io::Result<u64> {
    let dir = Path::new(scratch).join(format!("shuffle-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let paths: Vec<PathBuf> = (0..buckets)
        .map(|b| dir.join(format!("bucket-{b:04}.bin")))
        .collect();
    let n_buckets = usize::try_from(buckets).map_err(io::Error::other)?;
    let mut assign = Rng((seed ^ ASSIGN_SALT) | 1);
    {
        let mut ws = paths
            .iter()
            .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1 << 20, f)))
            .collect::<io::Result<Vec<_>>>()?;
        for (input, &n) in inputs.iter().zip(counts) {
            let mut r = File::open(input)?;
            let mut left = n;
            while left > 0 {
                let chunk = read_records(&mut r, left.min(1 << 15))?;
                for rec in &chunk {
                    ws[assign.below(n_buckets)].write_all(rec)?;
                }
                left -= chunk.len() as u64;
            }
        }
        for mut b in ws {
            b.flush()?;
        }
    }
    let mut written = 0;
    for p in &paths {
        let n = std::fs::metadata(p)?.len() / RECORD as u64;
        let mut recs = read_records(&mut File::open(p)?, n)?;
        std::fs::remove_file(p)?;
        fisher_yates(&mut recs, rng);
        w.write_all(recs.as_flattened())?;
        written += n;
    }
    std::fs::remove_dir(&dir)?;
    Ok(written)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh path under the temp dir, unique to this process and `name`.
    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "voyager-nnue-shuffle-{}-{name}",
            std::process::id()
        ))
    }

    /// Distinct records: the index in the first 8 bytes, the tag in the last.
    fn write_input(path: &Path, n: u64, tag: u8) -> Vec<[u8; RECORD]> {
        let recs: Vec<[u8; RECORD]> = (0..n)
            .map(|i| {
                let mut r = [0u8; RECORD];
                r[..8].copy_from_slice(&i.to_le_bytes());
                r[RECORD - 1] = tag;
                r
            })
            .collect();
        std::fs::write(path, recs.as_flattened()).unwrap();
        recs
    }

    fn read_all(path: &Path) -> Vec<[u8; RECORD]> {
        std::fs::read(path)
            .unwrap()
            .as_chunks::<RECORD>()
            .0
            .to_vec()
    }

    #[test]
    fn bucketed_shuffle_is_a_seeded_permutation() {
        let (a, b) = (tmp("a.bin"), tmp("b.bin"));
        let mut all = write_input(&a, 1000, 1);
        all.extend(write_input(&b, 337, 2));
        let scratch = tmp("scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        let inputs = [a.to_str().unwrap(), b.to_str().unwrap()];
        let run = |out: &str, seed| {
            let out = tmp(out);
            // 100 records of budget: 17 buckets for 1337 records.
            shuffle(
                &inputs,
                out.to_str().unwrap(),
                seed,
                3200,
                scratch.to_str().unwrap(),
            )
            .unwrap();
            let recs = read_all(&out);
            std::fs::remove_file(&out).unwrap();
            recs
        };
        let (x, y, z) = (run("x.bin", 7), run("y.bin", 7), run("z.bin", 8));
        assert_eq!(x, y, "same seed, same output");
        assert_ne!(x, z, "another seed, another permutation");
        assert_ne!(x, all, "not the identity");
        let mut sorted = x.clone();
        sorted.sort_unstable();
        all.sort_unstable();
        assert_eq!(sorted, all, "a permutation of the inputs");
        assert_eq!(
            std::fs::read_dir(&scratch).unwrap().count(),
            0,
            "buckets removed"
        );
        for p in [a, b, scratch] {
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_dir(&p);
        }
    }

    #[test]
    fn small_input_keeps_the_in_memory_permutation() {
        let (input, out) = (tmp("small.bin"), tmp("small-out.bin"));
        let mut expected = write_input(&input, 500, 0);
        let mut rng = Rng(20_261_002 | 1);
        for i in (1..expected.len()).rev() {
            expected.swap(i, rng.below(i + 1));
        }
        shuffle(
            &[input.to_str().unwrap()],
            out.to_str().unwrap(),
            20_261_002,
            SHUFFLE_BUDGET,
            ".",
        )
        .unwrap();
        assert_eq!(read_all(&out), expected);
        std::fs::remove_file(&input).unwrap();
        std::fs::remove_file(&out).unwrap();
    }

    #[test]
    fn refuses_to_overwrite_an_input() {
        let input = tmp("self.bin");
        write_input(&input, 10, 0);
        let p = input.to_str().unwrap();
        assert!(shuffle(&[p], p, 1, SHUFFLE_BUDGET, ".").is_err());
        assert_eq!(read_all(&input).len(), 10, "input untouched");
        std::fs::remove_file(&input).unwrap();
    }
}
