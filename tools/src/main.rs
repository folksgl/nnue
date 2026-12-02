//! Tools for training and releasing voyager-nnue nets. Run with no arguments for usage.

mod check;
mod data;
mod float;
mod pgn;
mod prep;
mod release;

use std::process::ExitCode;

const USAGE: &str = "\
nnue-tools convert OUT.bin < dump.tsv        binpack_tool dump rows → bulletformat records
nnue-tools shuffle OUT.bin SEED IN.bin... [--budget-mib N] [--scratch DIR]
           shuffle the inputs' records together in bounded memory (default 6144 MiB; bucket
           files go under --scratch, default OUT's directory, never /tmp)
nnue-tools pgn OUT.bin [--val VAL.bin] [--val-every 100] [--report REPORT.json] < games.pgn
           OpenBench DATAGEN PGNs (COMPACT {score/depth} comments) → bulletformat records
nnue-tools fit-k DATA.bin [LIMIT]            sigmoid scale that best predicts game results
nnue-tools random-net OUT.vynn SEED [--arch 2|1]  a valid random net, for testing the checks
nnue-tools export RAW.bin OUT.vynn           quantize bullet's raw.bin into a net file
nnue-tools eval-val RAW.bin VAL.bin [--net NET.vynn] [--limit N] [--wdl F] [--eval-scale F]
nnue-tools check NET.vynn [--val VAL.bin] [--games N] [--plies N] [--symmetry N] [--seed N]
nnue-tools vectors NET.vynn FENS OUT.tsv     exact evaluate() outputs for a FEN list
nnue-tools verify-vectors NET.vynn VECTORS.tsv
nnue-tools release ID --raw RAW.bin --config CONFIG.tsv --val VAL.bin --date YYYY-MM-DD
           [--data datasets/lichess-12f0c71a908c9626.json] [--fens tools/vectors.fens]
           --data is the training data's dataset manifest (docs/TRAINING.md)";

fn flags(rest: &[String]) -> Result<std::collections::HashMap<String, String>, String> {
    rest.chunks(2)
        .map(|kv| match kv {
            [k, v] if k.starts_with("--") => Ok((k[2..].to_string(), v.clone())),
            _ => Err(format!("bad arguments: {rest:?}")),
        })
        .collect()
}

fn run(args: &[String]) -> Result<bool, String> {
    let s = |e: std::io::Error| e.to_string();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["convert", out] => prep::convert(out).map(|()| true).map_err(s),
        ["shuffle", out, seed, rest @ ..] => {
            let seed = seed.parse().map_err(|_| "bad seed")?;
            let split = rest
                .iter()
                .position(|r| r.starts_with("--"))
                .unwrap_or(rest.len());
            let inputs = &rest[..split];
            if inputs.is_empty() {
                return Err(USAGE.to_string());
            }
            let f = flags(&args[3 + split..])?;
            let budget = f
                .get("budget-mib")
                .map_or(Ok(prep::SHUFFLE_BUDGET >> 20), |v| v.parse::<u64>())
                .map_err(|_| "bad --budget-mib")?
                << 20;
            let scratch = f
                .get("scratch")
                .cloned()
                .unwrap_or_else(|| match std::path::Path::new(out).parent() {
                    Some(p) if !p.as_os_str().is_empty() => p.display().to_string(),
                    _ => ".".to_string(),
                });
            prep::shuffle(inputs, out, seed, budget, &scratch)
                .map(|()| true)
                .map_err(s)
        }
        ["pgn", out, ..] => {
            let f = flags(&args[2..])?;
            let every = f
                .get("val-every")
                .map_or(Ok(100), |v| v.parse::<u64>())
                .map_err(|_| "bad --val-every")?;
            pgn::convert(
                out,
                f.get("val").map(String::as_str),
                every,
                f.get("report").map(String::as_str),
            )
            .map(|()| true)
            .map_err(s)
        }
        ["fit-k", data, rest @ ..] => {
            let limit = rest
                .first()
                .map_or(Ok(5_000_000), |l| l.parse())
                .map_err(|_| "bad limit")?;
            prep::fit_k(data, limit).map(|()| true).map_err(s)
        }
        ["random-net", out, seed, ..] => {
            let seed: u64 = seed.parse().map_err(|_| "bad seed")?;
            let f = flags(&args[3..])?;
            let rows = match f.get("arch").map_or("2", String::as_str) {
                "1" => voyager_nnue::INPUTS,
                "2" => voyager_nnue::FEATURES,
                _ => return Err("bad --arch: 1 or 2".to_string()),
            };
            let bytes = random_net(seed, rows)?;
            std::fs::write(out, bytes).map(|()| true).map_err(s)
        }
        ["export", raw, out] => float::export(raw, out).map(|()| true).map_err(s),
        ["eval-val", raw, val, ..] => {
            let f = flags(&args[3..])?;
            let num = |k: &str, d: f64| {
                f.get(k)
                    .map_or(Ok(d), |v| v.parse())
                    .map_err(|_| format!("bad --{k}"))
            };
            float::eval_val(
                raw,
                val,
                f.get("net").map(String::as_str),
                num("limit", 200_000.0)? as usize,
                num("wdl", 0.0)?,
                num("eval-scale", f64::from(voyager_nnue::SCALE))?,
            )
            .map(|(pass, _)| pass)
            .map_err(s)
        }
        ["check", net, ..] => {
            let f = flags(&args[2..])?;
            let num = |k: &str, d: usize| {
                f.get(k)
                    .map_or(Ok(d), |v| v.parse())
                    .map_err(|_| format!("bad --{k}"))
            };
            check::run(&check::CheckArgs {
                net,
                val: f.get("val").map(String::as_str),
                games: num("games", 10_000)?,
                plies: num("plies", 200)?,
                symmetry: num("symmetry", 200_000)?,
                seed: num("seed", 20_261_002)? as u64,
            })
            .map(|(pass, _)| pass)
            .map_err(s)
        }
        ["vectors", net, fens, out] => release::vectors(net, fens, out)
            .map(|n| {
                println!("{n} vectors → {out}");
                true
            })
            .map_err(s),
        ["verify-vectors", net, tsv] => release::verify_vectors(net, tsv).map_err(s),
        ["release", id, ..] => {
            let f = flags(&args[2..])?;
            let get = |k: &str| f.get(k).map(String::as_str).ok_or(format!("missing --{k}"));
            release::release(&release::ReleaseArgs {
                id,
                raw: get("raw")?,
                config: get("config")?,
                val: get("val")?,
                date: get("date")?,
                data: get("data").unwrap_or("datasets/lichess-12f0c71a908c9626.json"),
                fens: get("fens").unwrap_or("tools/vectors.fens"),
            })
            .map_err(s)
        }
        _ => Err(USAGE.to_string()),
    }
}

/// Random but valid parameters with `rows` feature-transformer rows (`INPUTS` for arch 1,
/// `FEATURES` for arch 2): |bias| ≤ 1000, |ft weight| ≤ 900, |out weight| ≤ 128.
fn random_net(seed: u64, rows: usize) -> Result<Vec<u8>, String> {
    use voyager_nnue::{HIDDEN, OUTPUT_BUCKETS};
    let mut rng = data::Rng(seed | 1);
    let mut ints = |n: usize, m: i64| -> Vec<i64> {
        (0..n)
            .map(|_| (rng.next() % (2 * m as u64 + 1)) as i64 - m)
            .collect()
    };
    let ft_w: Vec<i16> = ints(rows * HIDDEN, 900)
        .into_iter()
        .map(|v| v as i16)
        .collect();
    let ft_b: Vec<i16> = ints(HIDDEN, 1000).into_iter().map(|v| v as i16).collect();
    let out_w: Vec<i16> = ints(OUTPUT_BUCKETS * 2 * HIDDEN, 128)
        .into_iter()
        .map(|v| v as i16)
        .collect();
    let out_b: Vec<i32> = ints(OUTPUT_BUCKETS, 200_000)
        .into_iter()
        .map(|v| v as i32)
        .collect();
    voyager_nnue::encode(&ft_w, &ft_b, &out_w, &out_b).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}
