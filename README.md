# voyager-nnue

The neural network (NNUE) that evaluates positions in [Voyager](https://github.com/folksgl/voyager-rs),
a chess engine written in Rust. This repo holds the code that trains it, the trained networks, and
the small crate Voyager uses to run them.

| Folder | What's in it |
| --- | --- |
| [`crates/voyager-nnue`](crates/voyager-nnue) | The inference crate: no dependencies, AVX2 and AVX-512, bit-identical on every CPU |
| [`release`](release) | Trained networks, each with its provenance and test vectors |
| [`tools`](tools) | `nnue-tools`: prepares training data, and exports and checks networks |
| [`trainer`](trainer) | The training program, built on [bullet](https://github.com/jw1912/bullet) |
| [`datasets`](datasets) | What each training set was made from |
| [`docs`](docs) | The [architecture](docs/ARCHITECTURE.md), the [file format](docs/FORMAT.md) and [how to train a network](docs/TRAINING.md) |

Voyager 1.1.0 uses the network in [`release/k1m-80`](release/k1m-80).

## Use the crate

It isn't on crates.io, so depend on it by git and pin a commit:

```toml
voyager-nnue = { git = "https://github.com/folksgl/nnue", rev = "<commit>" }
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

The code and the networks are licensed MIT or Apache-2.0, at your option
([MIT](LICENSE-MIT), [Apache-2.0](LICENSE-APACHE)).

**The trainer is different once built.** Its source is under the same licence, but it links GPL and
AGPL libraries, so a compiled trainer falls under those licences. It's a separate workspace for that
reason, and no compiled trainer is distributed. Voyager and the `voyager-nnue` crate don't use it.
