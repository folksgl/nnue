# Training and releasing a net

The commands below run from the repo root. Big files live in `data/` and `checkpoints/`, both
ignored by git.

## 1. Data

The binpacks come from Voyager's data-curation pipeline, which lives outside this repo
(`../training`, `data/binpack/<key>/`). Check their sha256 against `MANIFEST.json`, then convert
and shuffle:

```bash
B=../training/data/binpack/12f0c71a908c9626
../training/binpack_tool/binpack_tool dump $B/val_sf.binpack   | target/release/nnue-tools convert data/val.bin
../training/binpack_tool/binpack_tool dump $B/train_sf.binpack | target/release/nnue-tools convert data/train-unshuffled.bin
target/release/nnue-tools shuffle data/train.bin 20261002 data/train-unshuffled.bin
target/release/nnue-tools fit-k data/train.bin            # K for the trainer's eval scale (277.7 → SCALE 280)
```

`convert` checks every row: the stored score and result, relative to the side to move, must equal
the dump's.

`shuffle OUT SEED IN...` shuffles all its inputs' records together, so a data mix is one shuffle of
several converted files (bullet's loader reads several files one after another, unshuffled).
[`datasets/sf40n-lc0.json`](../datasets/sf40n-lc0.json) records the shuffle behind `k1m-80`'s
data. Inputs that fit in the memory budget (`--budget-mib`, default 6144) are shuffled in memory, with the same
permutation for a given seed as the original in-memory shuffle. Larger inputs go through bucket
files under `--scratch` (default: OUT's directory; never `/tmp`, a 12 GB tmpfs): peak memory is
about 0.8 × the budget, and the disk needs about twice the output until the buckets are consumed.

`binpack_tool` is the pipeline's data tool. It's built against nnue-pytorch's GPL headers, but it
only reads data and isn't part of this repo.

### Self-play data (OpenBench DATAGEN)

`ob pgns ID` (voyager-rs `tools/openbench-aws/`) fetches a finished DATAGEN workload's archive into
`data/pgns/ID.pgn.tar`: a tar of `.pgn.bz2` members whose moves carry COMPACT `{score/depth}`
comments, each the mover's search score in pawns. `pgn` turns them into records:

```bash
tar -xOf data/pgns/ID.pgn.tar | bzcat | target/release/nnue-tools pgn data/sp/ID.bin \
    --val data/sp/ID-val.bin --report data/sp/ID-report.json
```

Each scored move gives the position before it, the score in centipawns and the game's result,
both from the side to move's view. It drops positions with no score or a mate score, with
|score| > 3000, in check, or whose move is a capture or a promotion, and skips unfinished games.
Every 100th finished game (`--val-every`) goes to the holdout. The JSON report counts games,
positions, rejections by reason, results and piece counts. `fit-k` on self-play data comes out
far below the lichess set's 278: as with Leela's data, the results track the scores closely.

## 2. Train (bullet, CUDA)

There's no system CUDA toolkit. `CUDA_PATH` points at NVIDIA's runtime wheels, installed with
`uv pip install nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12` into
`data/cuda-venv`, with `data/cuda/lib64` symlinks to the unversioned library names.

```bash
(cd trainer && CUDA_PATH=$PWD/../data/cuda cargo build --release)
export LD_LIBRARY_PATH=$PWD/data/cuda/lib64:/usr/lib/wsl/lib
trainer/target/release/voyager-trainer --data data/train.bin --net-id v1a --out checkpoints/v1a --superbatches 40 --save-rate 5
```

`--buckets k8` trains arch 2: 8 king buckets with a factoriser (see
[ARCHITECTURE.md](ARCHITECTURE.md)). Without it the trainer builds arch 1. Voyager's current net,
`k1m-80`, came from

```bash
trainer/target/release/voyager-trainer --data data/sf40n-lc0.bin --net-id k1m --out checkpoints/k1m \
    --superbatches 80 --save-rate 20 --wdl-end 0.2 --buckets k8
```

Its full config, including the learning-rate and WDL schedule, is in its `PROVENANCE.json`.

`--init CHECKPOINT` starts from a saved checkpoint's weights (for example
`checkpoints/v1a/v1a-40`) instead of a random net, with fresh optimiser moments and the schedule
given on the command line: the second stage of a staged recipe. The checkpoint's `raw.bin`
sha256 goes into the config as `init-raw-sha256`.

On the RTX 3070 Ti the arch-1 run above goes at about 3.5M positions/s, which is about 29 s per
superbatch of 100M positions.

## 3. Pick a checkpoint and release

```bash
for c in checkpoints/v1a/v1a-*/; do target/release/nnue-tools eval-val $c/raw.bin data/val.bin; done
target/release/nnue-tools release <id> --raw checkpoints/v1a/v1a-N/raw.bin \
    --config checkpoints/v1a/v1a.config.tsv --val data/val.bin --date YYYY-MM-DD \
    [--data datasets/<manifest>.json]
scripts/ci.sh      # also re-verifies every bundle's test vectors on each instruction path
```

`release` refuses to run on a dirty git tree, and refuses to write a bundle when a check fails. It
writes `release/<id>/` containing:
- `<id>.vynn`;
- `PROVENANCE.json`: sha256, commits, data, labels, licenses, check results and the
  quantization-error numbers;
- `test_vectors.tsv`.

`--data` names the training data's manifest in `datasets/` (default: the lichess set). A
**source** manifest holds the `data` and `labels` sections that go into PROVENANCE.json verbatim,
and its converted files' paths, record counts and sha256. A **mix** manifest lists its source
manifests, the shuffle that joined them and the shuffled file. Its PROVENANCE `data` is
`{mix, sources: [...]}` and its `labels` a list, one entry per source. `release` refuses a
manifest whose training file isn't the config's `data`, or doesn't hold the recorded number of
records. It also records the checkpoint directory and superbatch (`trainer.checkpoint`). For a
net trained with `--init`, it records the released net it started from (`trainer.init`), found by
its raw weights' sha256, with that net's data and labels. An init net that was never released is
an error.

Voyager adopts a bundle only after its own SPRT passes.
