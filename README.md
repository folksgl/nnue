# voyager-nnue

[![Licence](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

The neural network that evaluates positions in [Voyager](https://github.com/folksgl/voyager-rs), a
chess engine written in Rust that you can play at [voyager-chess.com](https://voyager-chess.com).
This repo holds the code that trains the network, every network trained so far, and the small crate
Voyager uses to run them.

An NNUE ("efficiently updatable neural network") scores a chess position, and it's built so that
after a move the engine updates only the few inputs that changed instead of recomputing everything.
That's what lets Voyager evaluate millions of positions a second.

| Folder | What's in it |
| --- | --- |
| [`crates/voyager-nnue`](crates/voyager-nnue) | The inference crate: no dependencies, AVX2 and AVX-512, bit-identical on every CPU |
| [`release`](release) | Trained networks, each with its provenance and test vectors |
| [`tools`](tools) | `nnue-tools`: prepares training data, and exports and checks networks |
| [`trainer`](trainer) | The training program, built on [bullet](https://github.com/jw1912/bullet) |
| [`datasets`](datasets) | What each training set was made from |
| [`docs`](docs) | The [architecture](docs/ARCHITECTURE.md), [file format](docs/FORMAT.md) and [how to train a network](docs/TRAINING.md) |

## The current network

Voyager 1.1.0 and 1.2.0 use [`k1m-80`](release/k1m-80):

```
each side:  768 piece-square inputs × 8 king buckets ──► 512  (i16, SCReLU)
output:     [side to move 512 | other side 512] ──► 1, one of 8 output buckets by piece count
```

It was trained on 520 million positions:

- 116 million from Lichess Elite games, scored by Stockfish 19 at 40,000 nodes;
- 404 million from Leela Chess Zero's training data.

The file is 6.3 MB. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the architecture in full.

## How networks are made and checked

**A network ships only if it wins games.** Each candidate replaces Voyager's current network on a
branch and plays an SPRT on Voyager's
[OpenBench fleet](https://github.com/folksgl/voyager-rs/tree/main/tools/openbench-aws). It ships
only if it gains Elo. Of the 13 networks in `release/`, four have been Voyager's:

| Network | What changed | Gain over the one before (short / long games) |
| --- | --- | --- |
| `v1a-40` | The first network, Lichess games only (Voyager 1.0.0) | — |
| `v1a-30` | An earlier checkpoint of the same run | +7.0 / +4.8 Elo |
| `v2m-60` | Leela's training data mixed in, 483 million positions | +74.8 / +67.5 Elo |
| `k1m-80` | Eight king buckets, 520 million positions | +76.9 / +59.0 Elo |

The others lost or were experiments, and their results are in Voyager's
[test log](https://github.com/folksgl/voyager-rs/blob/main/docs/sprt.md).

**The same answer on every CPU.** Inference is integer-only, and every path wraps on overflow the
same way. So the scalar, AVX2 and AVX-512 builds give bit-identical results, and an incremental
update always equals a full refresh. Each network carries 40 test vectors. Voyager's release
pipeline reproduces them exactly on AVX-512 hardware.

**Every network passes the same checks before release.** For `k1m-80`, `nnue-tools check` played
10,000 random games:

- 3.5 million incremental updates, every one equal to a refresh;
- colour symmetry exact on 2.1 million positions.

On 200,000 held-out positions, the integer network matched its float model to within 1 centipawn.
Quantization moved scores by 3.8 centipawns on average.

**A bad file can't crash the engine.** The loader checks the header, the length and a checksum. It
rejects any network whose values could overflow, and it returns an error rather than panicking. The
crate has no dependencies, and its only `unsafe` code is the two SIMD kernels.

**Every network records where it came from.** Its `PROVENANCE.json` holds:

- the hash of every data file and of the network itself;
- the engine and node count that labelled the positions;
- the trainer's commit and settings;
- the results of the checks above.

## Use the crate

It isn't on crates.io, so depend on it by git and pin a commit:

```toml
voyager-nnue = { git = "https://github.com/folksgl/voyager-nnue", rev = "<commit>" }
```

The [crate's README](crates/voyager-nnue/README.md) covers the API and the rules for updating
accumulators. A network is a plain file you load or embed with `include_bytes!`.

## Train a network

Training needs an NVIDIA GPU and data in the binpack format. The data itself isn't in this repo, and
neither is the pipeline that builds it. [`docs/TRAINING.md`](docs/TRAINING.md) covers the steps from
data to a released network, and assumes the author's folder layout.

## Training data

- **Lichess games** from the [Lichess Elite Database](https://database.nikonoel.fr) (CC0), with
  positions scored by [Stockfish](https://stockfishchess.org).
- **[Leela Chess Zero](https://lczero.org) training data,** which is made available under the
  [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/) (contents:
  [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/)). Networks trained on
  it contain information from that database.

Each network's `PROVENANCE.json` lists exactly which data it was trained on. No code or network from
Stockfish or Leela Chess Zero is used.

## Licence

The code and the networks are licensed MIT ([LICENSE](LICENSE)). Copies obtained before
2026-12-08 were also offered under Apache-2.0.

**The trainer is different once built.** Its source is MIT too, but it links GPL and AGPL libraries,
so a compiled trainer falls under those licences. It's a separate workspace for that reason, and no
compiled trainer is distributed. Voyager and the `voyager-nnue` crate don't use it.
