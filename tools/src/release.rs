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

/// The net's arch id (from its header), a description, and the first crate version that reads it.
fn net_architecture(bytes: &[u8]) -> io::Result<(u32, String, &'static str)> {
    let id = bytes
        .get(8..12)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| other("net is shorter than its header"))?;
    let tail =
        "-> 512) x 2 perspectives -> SCReLU -> 1 x 8 material buckets; QA 255, QB 64, SCALE 280";
    match id {
        1 => Ok((
            1,
            format!("(768 inputs, horizontally mirrored, no king buckets {tail}"),
            "0.1.0",
        )),
        2 => Ok((
            2,
            format!(
                "(768 inputs x 8 king buckets, horizontally mirrored; bucket layout over the \
                 mirrored half-board by rank, file pairs a/h b/g c/f d/e: {:?} {tail}",
                voyager_nnue::KING_BUCKET_LAYOUT
            ),
            "0.2.0",
        )),
        _ => Err(other(format!("unknown arch id {id}"))),
    }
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

/// The training data's `data` and `labels` sections for PROVENANCE.json, from a dataset manifest.
///
/// A `source` manifest holds both sections verbatim, plus its converted files. A `mix` manifest
/// names its sources (paths to source manifests), the shuffle that joined them and the shuffled
/// file; its `data` is `{mix, sources: [each source's data]}` and its `labels` the list of each
/// source's labels. The trainer config's `data` path must be the file the manifest describes,
/// and that file, when present here, must hold the recorded number of records.
fn data_provenance(manifest: &str, config: &Value) -> io::Result<(Value, Value)> {
    let m = read_json(Path::new(manifest))?;
    let (data, labels, file) = match m["kind"].as_str() {
        Some("source") => (
            m["data"].clone(),
            m["labels"].clone(),
            m["converted"]["train"].clone(),
        ),
        Some("mix") => {
            let mut sources = Vec::new();
            let mut labels = Vec::new();
            for s in m["sources"].as_array().into_iter().flatten() {
                let path = s
                    .as_str()
                    .ok_or_else(|| other(format!("{manifest}: a source is not a path")))?;
                let src = read_json(Path::new(path))?;
                if src["kind"] != "source" {
                    return Err(other(format!("{path}: not a source manifest")));
                }
                sources.push(src["data"].clone());
                labels.push(src["labels"].clone());
            }
            if sources.is_empty() {
                return Err(other(format!("{manifest}: a mix with no sources")));
            }
            let data = json!({
                "mix": { "id": m["id"], "shuffle": m["shuffle"], "file": m["file"] },
                "sources": sources,
            });
            (data, Value::Array(labels), m["file"].clone())
        }
        _ => return Err(other(format!("{manifest}: kind is neither source nor mix"))),
    };
    if data.is_null() || labels.is_null() {
        return Err(other(format!("{manifest}: no data or labels section")));
    }
    let path = file["path"]
        .as_str()
        .ok_or_else(|| other(format!("{manifest}: no training file path")))?;
    if config["data"].as_str() != Some(path) {
        return Err(other(format!(
            "the net was trained on {}, but {manifest} describes {path}",
            config["data"]
        )));
    }
    if let (Ok(meta), Some(records)) = (std::fs::metadata(path), file["records"].as_u64())
        && meta.len() != records * crate::data::RECORD as u64
    {
        return Err(other(format!(
            "{path} holds {} records, {manifest} says {records}",
            meta.len() / crate::data::RECORD as u64
        )));
    }
    Ok((data, labels))
}

/// The checkpoint a raw.bin came from: its directory, and the superbatch when the directory is
/// named `<run>-<superbatch>` as the trainer names them.
fn checkpoint(raw: &str) -> Value {
    let dir = Path::new(raw).parent().unwrap_or(Path::new(""));
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let superbatch = name
        .rsplit_once('-')
        .and_then(|(_, n)| n.parse::<u64>().ok());
    json!({ "dir": dir.display().to_string(), "superbatch": superbatch })
}

/// For a net trained from `--init`: the released net it started from, found by its raw weights'
/// sha256 among `release/*/PROVENANCE.json`, with that net's data, labels and own init. `None`
/// for a net trained from scratch. An init net that was never released is an error, because
/// the bundle could not say what data shaped its starting weights.
fn init_provenance(config: &Value) -> io::Result<Option<Value>> {
    let Some(dir) = config["init"].as_str() else {
        return Ok(None);
    };
    let sha = config["init-raw-sha256"]
        .as_str()
        .ok_or_else(|| other("the config has init but no init-raw-sha256"))?;
    let mut ids: Vec<_> = std::fs::read_dir("release")?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    ids.sort();
    for id in ids {
        let Ok(p) = read_json(&Path::new("release").join(&id).join("PROVENANCE.json")) else {
            continue;
        };
        if p["trainer"]["raw_weights_sha256"] == sha {
            let mut init = json!({
                "checkpoint": dir,
                "raw_weights_sha256": sha,
                "release": id,
                "net_sha256": p["net"]["sha256"],
                "data": p["data"],
                "labels": p["labels"],
            });
            if !p["trainer"]["init"].is_null() {
                init["init"] = p["trainer"]["init"].clone();
            }
            return Ok(Some(init));
        }
    }
    Err(other(format!(
        "--init {dir} (raw sha256 {sha}) matches no release: release the initial net first"
    )))
}

pub struct ReleaseArgs<'a> {
    pub id: &'a str,
    pub raw: &'a str,
    pub config: &'a str,
    /// A dataset manifest (`datasets/*.json`): the training data's provenance.
    pub data: &'a str,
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
    let config = read_config(a.config)?;
    let (data, labels) = data_provenance(a.data, &config)?;
    let init = init_provenance(&config)?;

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

    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(&net_name), &bytes)?;
    std::fs::remove_file(&tmp_net)?;
    let net_path = dir.join(&net_name);
    let n_vectors = vectors(
        net_path.to_str().expect("utf-8"),
        a.fens,
        dir.join("test_vectors.tsv").to_str().expect("utf-8"),
    )?;

    let (arch_id, architecture, min_crate) = net_architecture(&bytes)?;
    let mut provenance = json!({
        "net": {
            "file": net_name,
            "sha256": sha256_hex(&bytes),
            "bytes": bytes.len(),
            "format_version": 1,
            "arch_id": arch_id,
            "license": "MIT OR Apache-2.0",
            "architecture": architecture,
        },
        "crate": { "name": "voyager-nnue", "version": crate_version()?, "reads_this_net_from": min_crate },
        "source": { "project": "voyager-nnue workspace (~/chess/nnue)", "commit": commit },
        "trainer": {
            "name": "bullet",
            "repository": "https://github.com/jw1912/bullet",
            "commit": bullet_commit()?,
            "license": "MIT",
            "config": config,
            "checkpoint": checkpoint(a.raw),
            "raw_weights_sha256": sha256_hex(&std::fs::read(a.raw)?),
            "quantization": "nnue-tools export: round-to-nearest of bullet's float raw.bin (QA 255 for the feature transformer, QB 64 for output weights, QA*QB for output biases)",
            "note": "bullet_lib depends unconditionally on sfbinpack (GPL-3.0) and montyformat (AGPL-3.0); the trainer binary links them but is never distributed, and training read only bulletformat records written by nnue-tools.",
        },
        "data": data,
        "labels": labels,
        "results": { "contempt": "none", "check": check_report, "float_vs_quantized": quant_report },
        "test_vectors": { "file": "test_vectors.tsv", "count": n_vectors },
        "created": a.date,
    });
    if let Some(init) = init {
        provenance["trainer"]["init"] = init;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> String {
        std::env::temp_dir()
            .join(format!(
                "voyager-nnue-release-{}-{name}",
                std::process::id()
            ))
            .display()
            .to_string()
    }

    fn source(path: &str, origin: &str, file: &str) {
        let m = json!({
            "kind": "source",
            "data": { "origin": origin },
            "labels": { "engine": origin },
            "converted": { "train": { "path": file, "records": 3 } },
        });
        std::fs::write(path, m.to_string()).unwrap();
    }

    #[test]
    fn a_source_manifest_gives_its_sections_verbatim() {
        let (m, bin) = (tmp("a.json"), tmp("a.bin"));
        source(&m, "A", &bin);
        std::fs::write(&bin, [0u8; 96]).unwrap();
        let (data, labels) = data_provenance(&m, &json!({ "data": bin })).unwrap();
        assert_eq!(
            (data, labels),
            (json!({"origin": "A"}), json!({"engine": "A"}))
        );
        // The config must name the manifest's file, and the file must hold its records.
        assert!(data_provenance(&m, &json!({ "data": "other.bin" })).is_err());
        std::fs::write(&bin, [0u8; 64]).unwrap();
        assert!(data_provenance(&m, &json!({ "data": bin })).is_err());
        std::fs::remove_file(&m).unwrap();
        std::fs::remove_file(&bin).unwrap();
    }

    #[test]
    fn a_mix_manifest_lists_every_source() {
        let (a, b, mix) = (tmp("ma.json"), tmp("mb.json"), tmp("mix.json"));
        source(&a, "A", "a.bin");
        source(&b, "B", "b.bin");
        let m = json!({
            "kind": "mix", "id": "ab", "sources": [a, b],
            "shuffle": { "seed": 5 }, "file": { "path": "ab.bin", "records": 6 },
        });
        std::fs::write(&mix, m.to_string()).unwrap();
        let (data, labels) = data_provenance(&mix, &json!({ "data": "ab.bin" })).unwrap();
        assert_eq!(data["mix"]["id"], "ab");
        assert_eq!(data["sources"], json!([{"origin": "A"}, {"origin": "B"}]));
        assert_eq!(labels, json!([{"engine": "A"}, {"engine": "B"}]));
        for p in [a, b, mix] {
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn checkpoint_reads_the_superbatch_from_the_directory() {
        assert_eq!(
            checkpoint("checkpoints/v1a/v1a-40/raw.bin"),
            json!({ "dir": "checkpoints/v1a/v1a-40", "superbatch": 40 })
        );
        assert_eq!(checkpoint("raw.bin")["superbatch"], Value::Null);
    }
}
