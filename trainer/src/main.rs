//! Trains a voyager-nnue net with bullet: arch 1, `(768hm -> 512)x2 -> SCReLU -> 1x8 (material
//! buckets)`, or with `--buckets k8` arch 2, the same with 8 king buckets
//! (`voyager_nnue::KING_BUCKET_LAYOUT`) and a 768 -> 512 factoriser merged in at save.
//!
//! Only `raw.bin` (float weights) is used downstream: `tools export` does the quantization.
//! The input mapping (`ChessBucketsMirrored` with one bucket, or with the crate's layout) and
//! `MaterialCount<8>` index features and buckets exactly as `voyager_nnue::feature_index` /
//! `output_bucket` do.

use std::{collections::BTreeMap, fs, process::exit};

use sha2::{Digest, Sha256};

use bullet::{
    game::{inputs::ChessBucketsMirrored, outputs::MaterialCount},
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

const HIDDEN: usize = 512;
const BUCKETS: usize = 8;

const USAGE: &str = "usage: voyager-trainer --data FILE --net-id ID [--out DIR] [--superbatches N]
    [--batches-per-superbatch N] [--batch-size N] [--lr F] [--lr-final F] [--wdl-start F]
    [--wdl-end F] [--eval-scale F] [--save-rate N] [--threads N] [--seed N] [--init CHECKPOINT]
    [--buckets none|k8]

--buckets k8 trains arch 2: 8 king buckets (voyager_nnue::KING_BUCKET_LAYOUT) with a factoriser,
both clipped to ±0.99 so the merged weights stay within ±1.98. The default, none, is arch 1.

--init CHECKPOINT starts from a saved checkpoint's weights (a directory holding raw.bin and
optimiser_state/, e.g. checkpoints/v1a/v1a-40), with fresh optimiser moments and the schedule
given here. The checkpoint's raw.bin sha256 goes into the config as init-raw-sha256.";

fn main() {
    let mut opts: BTreeMap<String, String> = [
        ("out", "checkpoints"),
        ("superbatches", "40"),
        ("batches-per-superbatch", "6104"),
        ("batch-size", "16384"),
        ("lr", "0.001"),
        ("lr-final", "0.000001"),
        ("wdl-start", "0.0"),
        ("wdl-end", "0.3"),
        ("eval-scale", "280"),
        ("save-rate", "5"),
        ("threads", "4"),
        ("seed", "20261002"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let args: Vec<String> = std::env::args().skip(1).collect();
    for pair in args.chunks(2) {
        match pair {
            [k, v] if k.starts_with("--") => {
                opts.insert(k[2..].to_string(), v.clone());
            }
            _ => fail(USAGE),
        }
    }
    let init = opts.get("init").cloned();
    if let Some(dir) = &init {
        let raw = fs::read(format!("{dir}/raw.bin")).unwrap_or_else(|e| fail(&format!("{dir}/raw.bin: {e}")));
        let hex: String = Sha256::digest(&raw).iter().map(|b| format!("{b:02x}")).collect();
        opts.insert("init-raw-sha256".to_string(), hex);
    }
    let layout: Option<[usize; 32]> = match opts.get("buckets").map(String::as_str) {
        None | Some("none") => None,
        Some("k8") => Some(voyager_nnue::KING_BUCKET_LAYOUT.map(usize::from)),
        Some(other) => fail(&format!("--buckets {other}: expected none or k8")),
    };
    if let Some(l) = layout {
        opts.insert("bucket-layout".to_string(), format!("{l:?}"));
    }
    let buckets = if layout.is_some() { voyager_nnue::KING_BUCKETS } else { 1 };
    let get =|k: &str| opts.get(k).cloned().unwrap_or_else(|| fail(&format!("missing --{k}\n{USAGE}")));
    let num = |k: &str| get(k).parse::<f64>().unwrap_or_else(|_| fail(&format!("--{k} is not a number")));

    let data = get("data");
    let net_id = get("net-id");
    let out = get("out");
    let superbatches = num("superbatches") as usize;
    let eval_scale = num("eval-scale") as f32;

    fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{out}: {e}")));
    let config: String = opts.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
    fs::write(format!("{out}/{net_id}.config.tsv"), config).unwrap_or_else(|e| fail(&e.to_string()));

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .seed(num("seed") as u64)
        // AdamW defaults clip weights to [-1.98, 1.98], so quantized values fit the crate's ranges.
        .optimiser(AdamW)
        .inputs(layout.map_or_else(ChessBucketsMirrored::default, ChessBucketsMirrored::new))
        .output_buckets(MaterialCount::<BUCKETS>)
        // raw.bin stores these in this order, untransformed, column-major (bullet writes raw.bin
        // from the weights by id, without SavedFormat transforms, so the factoriser is its own
        // block and nnue-tools adds it into every bucket):
        // l0w [768 * buckets][512], then with --buckets l0f [768][512], l0b [512], l1w [1024][8],
        // l1b [8].
        .save_format(
            &[
                Some(SavedFormat::id("l0w")),
                (buckets > 1).then(|| SavedFormat::id("l0f")),
                Some(SavedFormat::id("l0b")),
                Some(SavedFormat::id("l1w")),
                Some(SavedFormat::id("l1b")),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>(),
        )
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let mut l0 = builder.new_affine("l0", 768 * buckets, HIDDEN);
            if buckets > 1 {
                let l0f = builder.new_weights("l0f", Shape::new(HIDDEN, 768), InitSettings::Zeroed);
                l0.weights = l0.weights + l0f.repeat(buckets);
            }
            let l1 = builder.new_affine("l1", 2 * HIDDEN, BUCKETS);
            let stm = l0.forward(stm_inputs).screlu();
            let ntm = l0.forward(ntm_inputs).screlu();
            l1.forward(stm.concat(ntm)).select(output_buckets)
        });
    if buckets > 1 {
        // The factoriser and the bucket weights add up, so each is held to half of AdamW's ±1.98.
        let half = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", half);
        trainer.optimiser.set_params_for_weight("l0f", half);
    }
    if let Some(dir) = &init {
        // Weights only: the optimiser's moments start fresh for this schedule.
        trainer
            .optimiser
            .load_weights_from_file(&format!("{dir}/optimiser_state/weights.bin"))
            .unwrap_or_else(|e| fail(&format!("--init {dir}: {e:?}")));
    }

    let schedule = TrainingSchedule {
        net_id: net_id.clone(),
        eval_scale,
        steps: TrainingSteps {
            batch_size: num("batch-size") as usize,
            batches_per_superbatch: num("batches-per-superbatch") as usize,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::LinearWDL { start: num("wdl-start") as f32, end: num("wdl-end") as f32 },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: num("lr") as f32,
            final_lr: num("lr-final") as f32,
            final_superbatch: superbatches,
        },
        save_rate: num("save-rate") as usize,
    };
    let settings = LocalSettings {
        threads: num("threads") as usize,
        test_set: None,
        output_directory: &out,
        batch_queue_size: 64,
    };
    trainer.run(&schedule, &settings, &DirectSequentialDataLoader::new(&[data.as_str()]));
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    exit(2)
}
