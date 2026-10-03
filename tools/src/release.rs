//! Test vectors and the delivery bundle (requirements §4.3, §8.3, §8.4).
//!
//! A bundle `release/<id>/` holds the net file, `PROVENANCE.json` and `test_vectors.tsv`. It is
//! built only from a clean git tree, so `source.commit` identifies the exact code.

use std::{
    io::{self, Write},
    path::Path,
    process::Command,
};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use voyager_nnue::Network;

use crate::{check, data::Position, float};

fn other(msg: impl std::fmt::Display) -> io::Error {
    io::Error::other(msg.to_string())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Reads FENs (one per line; `#` starts a comment line).
fn read_fens(path: &str) -> io::Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect())
}

/// `vectors NET.vynn FENS OUT.tsv`: `fen \t piece_count \t eval` for each FEN.
pub fn vectors(net_path: &str, fens: &str, out: &str) -> io::Result<usize> {
    let net = Network::from_bytes(&std::fs::read(net_path)?).map_err(other)?;
    let mut text = String::from(
        "# voyager-nnue test vectors: fen, piece_count, evaluate() in cp from the side to move's view\n",
    );
    let fens = read_fens(fens)?;
    for fen in &fens {
        let board: cozy_chess::Board = fen.parse().map_err(|e| other(format!("{fen}: {e:?}")))?;
        let pos = Position::from_cozy(&board);
        text.push_str(&format!(
            "{fen}\t{}\t{}\n",
            pos.pieces.len(),
            pos.evaluate(&net)
        ));
    }
    std::fs::write(out, text)?;
    Ok(fens.len())
}

/// `verify-vectors NET.vynn VECTORS.tsv`: recomputes every vector with this build's SIMD path.
pub fn verify_vectors(net_path: &str, tsv: &str) -> io::Result<bool> {
    let net = Network::from_bytes(&std::fs::read(net_path)?).map_err(other)?;
    let (mut n, mut bad) = (0, 0);
    for line in std::fs::read_to_string(tsv)?
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split('\t').collect();
        let [fen, count, want] = f[..] else {
            return Err(other(format!("bad line: {line}")));
        };
        let board: cozy_chess::Board = fen.parse().map_err(|e| other(format!("{fen}: {e:?}")))?;
        let pos = Position::from_cozy(&board);
        let got = pos.evaluate(&net);
        n += 1;
        if count != pos.pieces.len().to_string() || want != got.to_string() {
            bad += 1;
            eprintln!(
                "mismatch: {fen}: want {count} pieces / {want} cp, got {} / {got}",
                pos.pieces.len()
            );
        }
    }
    println!(
        "{n} vectors, {bad} mismatches (simd path {})",
        voyager_nnue::simd_path()
    );
    Ok(bad == 0 && n > 0)
}

fn git(args: &[&str]) -> io::Result<String> {
    let out = Command::new("git").args(args).output()?;
    if !out.status.success() {
        return Err(other(format!(
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn read_json(path: &Path) -> io::Result<Value> {
    serde_json::from_str(&std::fs::read_to_string(path)?)
        .map_err(|e| other(format!("{}: {e}", path.display())))
}

/// The pinned bullet commit, from the trainer's lock file.
fn bullet_commit() -> io::Result<String> {
    let lock = std::fs::read_to_string("trainer/Cargo.lock")?;
    lock.lines()
        .find(|l| l.contains("github.com/jw1912/bullet") && l.contains('#'))
        .and_then(|l| l.rsplit('#').next())
        .map(|c| c.trim_end_matches('"').to_string())
        .ok_or_else(|| other("bullet commit not found in trainer/Cargo.lock"))
}

fn crate_version() -> io::Result<String> {
    let toml = std::fs::read_to_string("crates/voyager-nnue/Cargo.toml")?;
    toml.lines()
        .find_map(|l| {
            l.strip_prefix("version = \"")
                .map(|v| v.trim_end_matches('"').to_string())
        })
        .ok_or_else(|| other("version not found in crates/voyager-nnue/Cargo.toml"))
}

fn read_config(path: &str) -> io::Result<Value> {
    let mut map = serde_json::Map::new();
    for line in std::fs::read_to_string(path)?.lines() {
        if let Some((k, v)) = line.split_once('\t') {
            map.insert(k.to_string(), Value::String(v.to_string()));
        }
    }
    Ok(Value::Object(map))
}

pub struct ReleaseArgs<'a> {
    pub id: &'a str,
    pub raw: &'a str,
    pub config: &'a str,
    pub pipeline: &'a str,
    pub binpack_key: &'a str,
    pub val: &'a str,
    pub fens: &'a str,
    pub date: &'a str,
}

/// `release ID ...`: exports the net from `raw`, runs every check, writes the bundle.
pub fn release(a: &ReleaseArgs) -> io::Result<bool> {
    let status = git(&["status", "--porcelain"])?;
    if !status.is_empty() {
        return Err(other(format!("git tree is dirty; commit first:\n{status}")));
    }
    let commit = git(&["rev-parse", "HEAD"])?;
    let dir = Path::new("release").join(a.id);
    if dir.exists() {
        return Err(other(format!("{} already exists", dir.display())));
    }

    let bytes = float::FloatNet::load(a.raw)?.quantize().map_err(other)?;
    let net_name = format!("{}.vynn", a.id);
    let tmp_net = std::env::temp_dir().join(format!("{net_name}.{}", std::process::id()));
    std::fs::write(&tmp_net, &bytes)?;
    let tmp = tmp_net.to_str().expect("utf-8 temp path");

    println!("== check");
    let (check_ok, check_report) = check::run(&check::CheckArgs {
        net: tmp,
        val: Some(a.val),
        games: 10_000,
        plies: 200,
        symmetry: 200_000,
        seed: 20_261_002,
    })?;
    println!("== float vs quantized");
    let (gate_ok, quant_report) = float::eval_val(
        a.raw,
        a.val,
        Some(tmp),
        200_000,
        0.0,
        f64::from(voyager_nnue::SCALE),
    )?;
    if !check_ok || !gate_ok {
        std::fs::remove_file(&tmp_net)?;
        return Err(other(
            "check or float-vs-quantized gate failed: no bundle written",
        ));
    }

    let bp_dir = Path::new(a.pipeline)
        .join("data/binpack")
        .join(a.binpack_key);
    let pull = read_json(&bp_dir.join("PULL_OK.json"))?;
    let manifest = read_json(&bp_dir.join("MANIFEST.json"))?;
    let profile = pull["profile"].as_str().unwrap_or("full");
    let params = read_json(&Path::new(a.pipeline).join(format!("pipeline/params/{profile}.json")))?;
    let label = &manifest["spec"]["label"];

    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(&net_name), &bytes)?;
    std::fs::remove_file(&tmp_net)?;
    let net_path = dir.join(&net_name);
    let n_vectors = vectors(
        net_path.to_str().expect("utf-8"),
        a.fens,
        dir.join("test_vectors.tsv").to_str().expect("utf-8"),
    )?;

    let provenance = json!({
        "net": {
            "file": net_name,
            "sha256": sha256_hex(&bytes),
            "bytes": bytes.len(),
            "format_version": 1,
            "arch_id": 1,
            "license": "MIT OR Apache-2.0",
            "architecture": "(768 inputs, horizontally mirrored, no king buckets -> 512) x 2 perspectives -> SCReLU -> 1 x 8 material buckets; QA 255, QB 64, SCALE 280",
        },
        "crate": { "name": "voyager-nnue", "version": crate_version()? },
        "source": { "project": "voyager-nnue workspace (~/chess/nnue)", "commit": commit },
        "trainer": {
            "name": "bullet",
            "repository": "https://github.com/jw1912/bullet",
            "commit": bullet_commit()?,
            "license": "MIT",
            "config": read_config(a.config)?,
            "raw_weights_sha256": sha256_hex(&std::fs::read(a.raw)?),
            "quantization": "nnue-tools export: round-to-nearest of bullet's float raw.bin (QA 255 for the feature transformer, QB 64 for output weights, QA*QB for output biases)",
            "note": "bullet_lib depends unconditionally on sfbinpack (GPL-3.0) and montyformat (AGPL-3.0); the trainer binary links them but is never distributed, and training read only bulletformat records written by nnue-tools.",
        },
        "data": {
            "origin": "Lichess Elite Database (database.nikonoel.fr): lichess.org games (CC0), 2400+ vs 2200+, no bullet",
            "months": params["months"],
            "holdout_months": params["holdout_months"],
            "pipeline": {
                "project": "Voyager NNUE curation pipeline (~/chess/training, AWS us-east-2)",
                "profile": profile,
                "keys": pull["keys"],
                "select": params["select"],
                "filter": params["filter"],
            },
            "binpacks": manifest["files"],
            "conversion": "binpack_tool dump (a data tool built against nnue-pytorch's data_loader headers, GPL-3.0; not distributed) -> nnue-tools convert -> nnue-tools shuffle (seed 20261002)",
            "train_positions": manifest["files"]["train_sf.binpack"]["entries"],
            "val_positions": manifest["files"]["val_sf.binpack"]["entries"],
        },
        "labels": {
            "engine": label["sf_version"],
            "bench_signature": label["bench_signature"],
            "nodes": label["nodes"],
            "threads": 1,
            "hash_mb": label["hash_mb"],
            "score": "Stockfish normalised centipawns, side to move (curation spec Rule N2)",
            "note": "Labels come from another engine (Stockfish 19) and import its biases (D-43). No Stockfish code, net or trainer output is used.",
        },
        "results": { "contempt": "none", "check": check_report, "float_vs_quantized": quant_report },
        "test_vectors": { "file": "test_vectors.tsv", "count": n_vectors },
        "created": a.date,
    });
    let mut f = std::fs::File::create(dir.join("PROVENANCE.json"))?;
    f.write_all(
        serde_json::to_string_pretty(&provenance)
            .map_err(other)?
            .as_bytes(),
    )?;
    f.write_all(b"\n")?;
    println!(
        "wrote {} (net sha256 {})",
        dir.display(),
        sha256_hex(&bytes)
    );
    Ok(true)
}
