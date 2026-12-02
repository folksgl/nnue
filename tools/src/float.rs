//! The float model from bullet's `raw.bin`, an f64 forward pass, the quantizer (`export`), and the
//! float-vs-quantized report (`eval-val`).
//!
//! The float forward pass maps features with bullet's own rule (from `ChessBucketsMirrored`:
//! `[0, 384][colour] + 64·piece + square`, `^ 7` when the king is on files e–h, `^ 56` for the
//! other side, plus `768 · bucket` from bullet's expansion of the 32-square layout over the king's
//! stm-relative square) rather than with `voyager_nnue::feature_index`, so agreement between the
//! two paths also checks that the crate indexes features the way the trainer did.
//!
//! `raw.bin` holds `l0w`, then for a bucketed net bullet's factoriser `l0f` (768 rows, which
//! bullet writes as its own block because raw.bin skips save transforms), then `l0b`, `l1w`,
//! `l1b`. `l0w` has 768 rows (arch 1) or 768 per king bucket (arch 2); the size says which, and
//! [`FloatNet::load`] adds `l0f` into every bucket.

use std::{fs::File, io, io::BufReader};

use bulletformat::ChessBoard;
use voyager_nnue::{
    HIDDEN, INPUTS, KING_BUCKET_LAYOUT, KING_BUCKETS, Network, OUTPUT_BUCKETS, QA, QB, encode,
    output_bucket,
};

use crate::data::{Position, read_boards};

pub struct FloatNet {
    /// King buckets: 1 (arch 1) or `KING_BUCKETS` (arch 2).
    buckets: usize,
    /// `[INPUTS * buckets][HIDDEN]`.
    l0w: Vec<f32>,
    l0b: Vec<f32>,
    /// `[2 * HIDDEN][OUTPUT_BUCKETS]` (bullet's column-major `OUTPUT_BUCKETS x 2·HIDDEN`).
    l1w: Vec<f32>,
    l1b: Vec<f32>,
}

impl FloatNet {
    pub fn load(path: &str) -> io::Result<FloatNet> {
        let bytes = std::fs::read(path)?;
        // (king buckets, with a factoriser block)
        let layouts = [(1, false), (KING_BUCKETS, true), (KING_BUCKETS, false)];
        let sizes = |(buckets, factoriser): (usize, bool)| {
            [
                INPUTS * buckets * HIDDEN,
                if factoriser { INPUTS * HIDDEN } else { 0 },
                HIDDEN,
                2 * HIDDEN * OUTPUT_BUCKETS,
                OUTPUT_BUCKETS,
            ]
        };
        let total = |layout| 4 * sizes(layout).iter().sum::<usize>();
        let Some(layout) = layouts.into_iter().find(|&l| bytes.len() == total(l)) else {
            return Err(io::Error::other(format!(
                "{path}: {} bytes, expected {} (arch 1), {} (arch 2 with factoriser) or {} (arch 2)",
                bytes.len(),
                total(layouts[0]),
                total(layouts[1]),
                total(layouts[2])
            )));
        };
        let (buckets, sizes) = (layout.0, sizes(layout));
        let mut floats = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c));
        let mut take = |n: usize| -> Vec<f32> { floats.by_ref().take(n).collect() };
        let mut l0w = take(sizes[0]);
        let l0f = take(sizes[1]);
        if !l0f.is_empty() {
            for bucket in l0w.chunks_mut(l0f.len()) {
                for (w, f) in bucket.iter_mut().zip(&l0f) {
                    *w += f;
                }
            }
        }
        Ok(FloatNet {
            buckets,
            l0w,
            l0b: take(sizes[2]),
            l1w: take(sizes[3]),
            l1b: take(sizes[4]),
        })
    }

    /// Raw output (before the eval scale) for a stm-relative board.
    pub fn forward(&self, b: &ChessBoard) -> f64 {
        let flip = |ksq: u8| if ksq % 8 > 3 { 7 } else { 0 };
        let (stm_flip, ntm_flip) = (flip(b.ksq), flip(b.opp_ksq));
        // bullet's `ChessBucketsMirrored::new` expands the half-board table this way.
        let bucket = |ksq: u8| {
            let ksq = usize::from(ksq);
            let half = (ksq / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][ksq % 8];
            INPUTS * usize::from(KING_BUCKET_LAYOUT[half])
        };
        let (stm_base, ntm_base) = if self.buckets == 1 {
            (0, 0)
        } else {
            (bucket(b.ksq), bucket(b.opp_ksq))
        };
        let mut stm: Vec<f64> = self.l0b.iter().map(|&v| f64::from(v)).collect();
        let mut ntm = stm.clone();
        for (piece, square) in b.into_iter() {
            let c = usize::from(piece & 8 > 0);
            let pc = 64 * usize::from(piece & 7);
            let sq = usize::from(square);
            let fs = stm_base + (([0, 384][c] + pc + sq) ^ stm_flip);
            let fn_ = ntm_base + (([384, 0][c] + pc + (sq ^ 56)) ^ ntm_flip);
            for (h, &w) in stm
                .iter_mut()
                .zip(&self.l0w[fs * HIDDEN..(fs + 1) * HIDDEN])
            {
                *h += f64::from(w);
            }
            for (h, &w) in ntm
                .iter_mut()
                .zip(&self.l0w[fn_ * HIDDEN..(fn_ + 1) * HIDDEN])
            {
                *h += f64::from(w);
            }
        }
        let bucket = output_bucket(b.occ.count_ones() as u8);
        let screlu = |x: f64| x.clamp(0.0, 1.0).powi(2);
        let mut out = f64::from(self.l1b[bucket]);
        for (j, h) in stm.iter().chain(&ntm).enumerate() {
            out += screlu(*h) * f64::from(self.l1w[j * OUTPUT_BUCKETS + bucket]);
        }
        out
    }

    /// Quantizes to a voyager-nnue net file: round to nearest (ties away from zero).
    pub fn quantize(&self) -> Result<Vec<u8>, String> {
        fn q16(v: f32, scale: i32, what: &str) -> Result<i16, String> {
            let x = (f64::from(v) * f64::from(scale)).round();
            if x < f64::from(i16::MIN) || x > f64::from(i16::MAX) {
                return Err(format!("{what}: {v} × {scale} does not fit in i16"));
            }
            Ok(x as i16)
        }
        let ft_w = self
            .l0w
            .iter()
            .map(|&v| q16(v, QA, "l0w"))
            .collect::<Result<Vec<_>, _>>()?;
        let ft_b = self
            .l0b
            .iter()
            .map(|&v| q16(v, QA, "l0b"))
            .collect::<Result<Vec<_>, _>>()?;
        let mut out_w = Vec::with_capacity(OUTPUT_BUCKETS * 2 * HIDDEN);
        for bucket in 0..OUTPUT_BUCKETS {
            for j in 0..2 * HIDDEN {
                out_w.push(q16(self.l1w[j * OUTPUT_BUCKETS + bucket], QB, "l1w")?);
            }
        }
        let out_b: Vec<i32> = self
            .l1b
            .iter()
            .map(|&v| (f64::from(v) * f64::from(QA * QB)).round() as i32)
            .collect();
        encode(&ft_w, &ft_b, &out_w, &out_b).map_err(|e| e.to_string())
    }
}

impl FloatNet {
    /// The same float model with every parameter snapped to its quantization grid: the float
    /// forward pass on this is what the integer pass approximates, up to integer truncation.
    pub fn dequantized(&self) -> FloatNet {
        let snap = |v: &[f32], q: i32| -> Vec<f32> {
            v.iter()
                .map(|&x| ((f64::from(x) * f64::from(q)).round() / f64::from(q)) as f32)
                .collect()
        };
        FloatNet {
            buckets: self.buckets,
            l0w: snap(&self.l0w, QA),
            l0b: snap(&self.l0b, QA),
            l1w: snap(&self.l1w, QB),
            l1b: snap(&self.l1b, QA * QB),
        }
    }
}

/// `export RAW.bin OUT.vynn`.
pub fn export(raw: &str, out: &str) -> io::Result<()> {
    let net = FloatNet::load(raw)?;
    let bytes = net.quantize().map_err(io::Error::other)?;
    std::fs::write(out, &bytes)?;
    println!("exported {raw} → {out} ({} bytes)", bytes.len());
    Ok(())
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// `eval-val RAW.bin VAL.bin [--net NET.vynn] [--limit N] [--wdl F] [--eval-scale F]`: the training
/// loss on held-out data, and (with `--net`) how far the quantized crate output is from the float
/// model, in centipawns.
pub fn eval_val(
    raw: &str,
    val: &str,
    net_path: Option<&str>,
    limit: usize,
    wdl: f64,
    eval_scale: f64,
) -> io::Result<(bool, serde_json::Value)> {
    let float = FloatNet::load(raw)?;
    let boards = read_boards(BufReader::new(File::open(val)?), Some(limit))?;
    let mut loss = 0.0;
    for b in &boards {
        let target = wdl * f64::from(b.result) / 2.0
            + (1.0 - wdl) * sigmoid(f64::from(b.score) / eval_scale);
        loss += (sigmoid(float.forward(b)) - target).powi(2);
    }
    let val_loss = loss / boards.len() as f64;
    println!("positions {}", boards.len());
    println!("val loss  {val_loss:.6} (wdl {wdl}, eval scale {eval_scale})");
    let mut report = serde_json::json!({
        "positions": boards.len(), "val_loss": val_loss, "wdl": wdl, "eval_scale": eval_scale,
    });

    let Some(net_path) = net_path else {
        return Ok((true, report));
    };
    let net = Network::from_bytes(&std::fs::read(net_path)?).map_err(io::Error::other)?;
    let deq = float.dequantized();
    let mut deq_vs_quant = Vec::with_capacity(boards.len());
    let mut float_vs_deq = Vec::with_capacity(boards.len());
    let mut diffs = Vec::with_capacity(boards.len());
    let mut evals = Vec::with_capacity(boards.len());
    for b in &boards {
        let q = Position::from_board(b).evaluate(&net);
        let f = float.forward(b) * eval_scale;
        let d = deq.forward(b) * eval_scale;
        diffs.push((f64::from(q) - f).abs());
        deq_vs_quant.push((f64::from(q) - d).abs());
        float_vs_deq.push((d - f).abs());
        evals.push(f64::from(q));
    }
    diffs.sort_by(f64::total_cmp);
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let (p99, max) = (percentile(&diffs, 0.99), diffs[diffs.len() - 1]);
    println!("|quant - float| cp: mean {mean:.3}  p99 {p99:.2}  max {max:.2}");
    report["quant_minus_float_cp"] = serde_json::json!({"mean": mean, "p99": p99, "max": max});
    for (name, key, v) in [
        (
            "  integer vs snapped float",
            "integer_minus_snapped_float_cp",
            &mut deq_vs_quant,
        ),
        (
            "  snapped vs float (rounding)",
            "snapped_minus_float_cp",
            &mut float_vs_deq,
        ),
    ] {
        v.sort_by(f64::total_cmp);
        let m = v.iter().sum::<f64>() / v.len() as f64;
        report[key] =
            serde_json::json!({"mean": m, "p99": percentile(v, 0.99), "max": v[v.len() - 1]});
        println!(
            "{name} cp: mean {m:.3}  p99 {:.2}  max {:.2}",
            percentile(v, 0.99),
            v[v.len() - 1]
        );
    }
    evals.sort_by(f64::total_cmp);
    let clamp = evals.iter().filter(|e| e.abs() > 31_487.0).count();
    println!(
        "quantized eval cp: p1 {:.0}  p50 {:.0}  p99 {:.0}  min {:.0}  max {:.0}  |eval| > 31487: {clamp}",
        percentile(&evals, 0.01),
        percentile(&evals, 0.5),
        percentile(&evals, 0.99),
        evals[0],
        evals[evals.len() - 1]
    );
    report["eval_cp_percentiles"] = serde_json::json!({
        "p1": percentile(&evals, 0.01), "p50": percentile(&evals, 0.5), "p99": percentile(&evals, 0.99),
        "min": evals[0], "max": evals[evals.len() - 1], "above_31487": clamp,
    });
    // Correctness: the integer pass may differ from the float pass on the same (snapped) weights
    // only by integer truncation. Rounding the weights to their grids is a separate, expected cost
    // of QA = 255 / QB = 64, bounded loosely so a gross regression still fails.
    let (int_mean, int_max) = (
        report["integer_minus_snapped_float_cp"]["mean"]
            .as_f64()
            .unwrap_or(f64::MAX),
        report["integer_minus_snapped_float_cp"]["max"]
            .as_f64()
            .unwrap_or(f64::MAX),
    );
    let (rnd_mean, rnd_p99) = (
        report["snapped_minus_float_cp"]["mean"]
            .as_f64()
            .unwrap_or(f64::MAX),
        report["snapped_minus_float_cp"]["p99"]
            .as_f64()
            .unwrap_or(f64::MAX),
    );
    let exact = int_mean < 1.0 && int_max <= 1.5;
    let rounding = rnd_mean < 6.0 && rnd_p99 < 20.0;
    let pass = exact && rounding;
    report["gate"] = serde_json::json!({
        "integer_vs_snapped_float": {"rule": "mean < 1 cp and max <= 1.5 cp", "pass": exact},
        "rounding": {"rule": "mean < 6 cp and p99 < 20 cp", "pass": rounding},
        "pass": pass,
    });
    println!(
        "gate: integer vs snapped float (mean < 1, max <= 1.5) {}; rounding (mean < 6, p99 < 20) {}",
        if exact { "PASS" } else { "FAIL" },
        if rounding { "PASS" } else { "FAIL" }
    );
    Ok((pass, report))
}
