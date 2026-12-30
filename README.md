# How early can we skip a feed-forward row?

*Alexander Kamovich. December 2026.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25793570.svg)](https://doi.org/10.5281/zenodo.25793570)

On our Minitron-4B test set, 86% of the feed-forward units were zero. Skipping a column of the second matrix is easy once we know its input is zero. The awkward part is finding that out: by then we have already read a whole row of the first matrix.

We tried making that decision from the top bit of each stored weight code. Only 23% of the rows then needed a full read. On one of our three CPUs we would still leave the feature off.

[What it bought](#what-it-bought) · [Build and run](#build-and-run) · [Check the stored results without a model](#check-the-stored-results)

This repository holds the engine and its measurements. The engine is a CPU decoder for models whose feed-forward layers use a squared ReLU, stored as Q4_K GGUF; it was measured on Minitron-4B-Base. A companion note looks at the key–value cache of a looped model: [How much of its history does a looped model need?](https://github.com/aim-do/recurloop-inference-audit/blob/main/docs/recurloop.md) Neither needs the other.

A by-product of the same project is an open pull request to llama.cpp, [#35550](https://github.com/ggml-org/llama.cpp/pull/35550), which speeds up flash attention on x86 CPUs for batches of 2 to 63 tokens. The engine was measured without it.

## The rule

A feed-forward layer computes `u = W_up · x`, then `a = max(u, 0)²`, then `y = W_down · a`. In a Q4_K GGUF file every weight is a 4-bit code with a scale and an offset per block.

1. **A coarse value from the top bit.** Keep the most significant bit of each 4-bit code of `W_up`, together with the block scales and offsets the file already has, and compute a coarse value `c_j` of `u_j` for every unit. The engine packs these bits once at start, 64 rows side by side, so one pass over a cache line serves 64 units.
2. **A threshold for every unit.** On 2,048 calibration tokens, record for each unit the root-mean-square error `σ_j` of its coarse value against the exact one. No retraining.
3. **The decision.** If `c_j < −0.5 σ_j`, the unit is declared dead: the rest of its row is not read, and neither is its column in `W_down`. Otherwise the row product is computed in full from the stored codes.

On the evaluation set 23% of the rows needed the full read, and the share of live units fell from 14.0% to 11.9%.

**This rule is our own idea.** The closest published method we know is [SparseInfer](https://arxiv.org/abs/2411.12692), which predicts inactive units from the signs of the inputs and weights. We use the high bit of the stored Q4_K codes with their block scales and offsets, and each unit gets its own threshold, calibrated from the error of that estimate. The precedents of the other parts are [listed below](#prior-work).

To measure what the rule adds, we switch it on in an engine that already has two known tricks. `W_down` is stored a second time by columns, so that the columns of dead units are not read ([SpQt](https://arxiv.org/abs/2511.04477)). And the output layer is scored by a 2-bit sketch of all 256,000 rows, after which about 2% of the rows are recomputed exactly ([HiRE](https://arxiv.org/abs/2402.09360)).

## What it bought

Minitron-4B-Base in Q4_K_M on three rented servers, tokens per second:

| Configuration | Xeon 8562Y+, 13 threads | EPYC 9354, 13 threads | Xeon 8470, 22 threads | Loss vs. llama.cpp, nats |
|---|---:|---:|---:|---:|
| llama.cpp, same file | 32.7 | 21.3 | 45.1 | 0 |
| Engine, dense | 35.8 | 21.6 | 51.3 | +0.0006 ± 0.0009 |
| + dead columns | — | 24.8 | 55.0 | — |
| + two-pass output layer | 51.3 | 30.6 | 66.3 | +0.0039 ± 0.0018 |
| + early termination | 55.1 | 33.6 | 67.2 | +0.0144 ± 0.0038 |

Each row adds one change to the row above. Speed is for 64 tokens of context and 64 generated: medians of alternating rounds, six on the first two servers and eight on the third. llama.cpp and the engine ran with the same number of threads. On the two Xeons both were pinned to one NUMA node; on the EPYC the engine used the best setting of a small sweep over scheduling and pinning.

Loss was measured on the first server, on 64 sequences of 257 tokens, which is 256 next-token predictions per sequence, half C4 and half WikiText-2; ± is the 95% interval over sequences. Column skipping alone was not run on that set. In a separate check on eight sequences on the EPYC, the dense and the column-skipping paths averaged 2.542482 and 2.542486 nats per prediction.

- **All three against the dense engine:** 1.54x, 1.56x and 1.31x [1.21, 1.41]. Only the third server has an interval.
- **Early termination on against off,** with column skipping and the two-pass output layer enabled: +7%, +10% and +1% [−5%, +7%] in speed, and +0.0104 ± 0.0036 nats in loss.

![Minitron-4B-Base, Q4_K_M. Top: how much faster than the engine's dense mode, split into the two known tricks and early termination. Bottom: how much higher the next-token loss is than in the dense mode, split the same way.](figures/gain_and_loss.png)

Three quarters to nine tenths of the speed gain was there before our rule was switched on: 81%, 75% and 94% on the three servers. The rule is also the expensive part in loss: 0.0104 of the 0.0144 nats, worse on 55 of the 64 sequences. For scale, on the same sequences llama.cpp loses 0.021 nats when the file is taken one step down the quantisation ladder, from Q4_K_M to Q3_K_L.

**On the Xeon 8470 we would stop after the two-pass output layer.** The engine was already at 66.3 tokens per second there. Early termination took it to 67.2, and the interval includes no gain. On the other two CPUs it added 7–10%. Whether that is worth 0.01 nats has to be measured on the CPU you intend to use.

Why so little, when three quarters of the rows are no longer read in full? The engine's phase timers show it. On the EPYC they charge 9.1 ms per token to a dense pass over `W_up`. With the rule they charge 2.9 ms to the coarse pass over all rows and 3.7 ms to the full products of the rows that survive. In wall time the first matrix went from 9.6 to 7.1 ms; on the two Xeons, from 6.0 to 4.7 and from 4.0 to 3.5. Meanwhile the attention projections, which nothing here touches, take 4 to 11 ms.

![EPYC 9354, 13 threads. Time of one token by phase in the dense mode, with the two known tricks, and with early termination added.](figures/phases.png)

Packing the extra copies has its own price: peak memory rose from 2.6 to 3.6 GiB, for a 2.5 GiB file. Our byte model, which counts logical reads of weights and not memory traffic, gives 2,145 MiB per token in dense mode, 1,676 with dead columns, 1,262 with the two-pass output layer and 1,037 with early termination.

A four-core rerun of the engine reproduced all 64 per-sequence losses in each mode to six decimal places, at 7.2, 12.2 and 13.4 tokens per second.

## What we would do

- **Start with the dead columns of `W_down`.** Dropping a column whose input is zero changes nothing in the product. On its own it was worth 15% on the EPYC and 7% on the Xeon 8470.
- **Add the two-pass output layer when the vocabulary is large** and about 0.003 nats are acceptable. Together these two take 0.9 GiB of extra memory.
- **Leave early termination off until you have measured it on your own CPU.** On our test set it cost 0.010 nats and bought between 1% and 10%.

## Would this help a looped model?

We have not run the engine on one. Recurloop, the looped model of the companion note, uses the same activation: on one passage 83% of the units of its core were zero in a loop, 96% in the layers before the core and 87% after it.

But the gain of a single sequence does not carry over to a batch. The two passes of a Recurloop token share one matrix product, and so do the sequences of a batch, and a column has to be read if any row needs it. On Recurloop-113M one pass touches 21–22% of the core's units, the two passes together 26%, and three sequences decoded together 54%.

As ratios of weight bytes, for the block matrices alone and with the active share of that single passage: skipping dead columns of `W_down` would read 1.4 times less, and skipping the rows of `W_up` as well, if every dead unit were known in advance, 2.3 times less. A third of the bytes are attention projections, which nothing here touches. Published ways to shrink those need training: an identity in place of the query matrix ([Karbevski et al.](https://arxiv.org/abs/2510.23912)), a Walsh–Hadamard transform in place of the output matrix ([Aggarwal et al.](https://arxiv.org/abs/2603.08343)), experts in the value and output projections ([SwitchHead](https://arxiv.org/abs/2312.07987), applied to a shared-layer model in [MoEUT](https://arxiv.org/abs/2405.16039)).

On a GPU none of this has worked for us: our naive sparse and 4-bit kernels were 5–34 times slower than the stock ones at this model size. The scripts and result files of the Recurloop measurements are in the [repository of the companion note](https://github.com/aim-do/recurloop-inference-audit/blob/main/results/README.md).

## Prior work

Each part of the rule has a precedent:

- deciding from the most significant bits before computing the rest: PredictiveNet (Lin et al., 2017) and Prediction Based Execution (Song et al., 2018), as described in SnaPEA and BitFair, and a patent of TSMC, US 12,675,548;
- a threshold for every output channel, chosen on data: SnaPEA (Akhlaghi et al., 2018), for convolutional networks;
- thresholds from the statistics of partial sums, without retraining: [de Saint-Germain et al.](https://arxiv.org/abs/2608.06177), [ExPrune](https://arxiv.org/abs/2506.02210);
- bit planes from the most significant one down, with a learned threshold: [BitFair](https://arxiv.org/abs/2607.05445);
- predicting the dead units of a ReLU language model from the signs of inputs and weights, and skipping both matrices: [SparseInfer](https://arxiv.org/abs/2411.12692); for convolutional networks, SeerNet (Cao et al., 2019);
- early termination by bit planes for attention in hardware: [BitStopper](https://arxiv.org/abs/2512.06457), [PADE](https://arxiv.org/abs/2512.14322), [MCBP](https://arxiv.org/abs/2509.10372).

What we have not seen is the combination: the predictor is a bit plane of the same stored block-quantised codes with the file's own scales, each unit's threshold comes from the error statistics of that unit, and it runs on an unmodified GGUF file on a CPU.

## Build and run

The engine is research code: one C++ file, one sequence at a time, greedy decoding. It was built with GCC 13 on Linux; the MSVC branch of the build file is untested. It links against `ggml` from llama.cpp; the recorded runs used commit `483cab3`.

```bash
git clone https://github.com/aim-do/ffn-skip-engine && cd ffn-skip-engine
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 483cab3dd913fffcce1ce86edeb3617a7672936f
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_DIR=$PWD/llama.cpp/ggml
cmake --build build --target ffn_skip_engine

# model: bartowski/Minitron-4B-Base-GGUF, file Minitron-4B-Base-Q4_K_M.gguf (2.7 GB)
# tokenizer and config: nvidia/Minitron-4B-Base, files tokenizer.json and config.json
# text: allenai/c4, files en/c4-validation.00000-of-00008.json.gz and en/c4-train.00000-of-01024.json.gz
#       Salesforce/wikitext, folder wikitext-2-raw-v1: test-00000-of-00001.parquet saved as wt2_test.parquet,
#       train-00000-of-00001.parquet saved as wt2_train.parquet
python3 make_tokens.py tokenizer.json c4-validation.00000-of-00008.json.gz wt2_test.parquet \
    c4-train.00000-of-01024.json.gz wt2_train.parquet eval_16k.bin cal_2k.bin config.json
sha256sum eval_16k.bin cal_2k.bin
./run_checks.sh build/ffn_skip_engine Minitron-4B-Base-Q4_K_M.gguf eval_16k.bin cal_2k.bin out 4
```

The token files of the recorded runs have these SHA-256 sums:

```
df0eb7370be4c297f675275a78edb100ead1433d665bd9bdcdacb8257d176246  eval_16k.bin
3e322b6e4ba415efd5457059de064b4d87ec08d14c09b0844a6b5531c7b0b0c7  cal_2k.bin
```

`make_tokens.py` needs `tokenizers` and `pyarrow`; it prints the architecture arguments that `run_checks.sh` passes to the engine. `run_checks.sh` calibrates the thresholds and the output sketch, measures speed in three alternating rounds and then the loss on 16,384 predictions in each of the three modes. It stops if an engine run fails or a report is incomplete, and it refuses to write into a folder that already has results; `python3 test_run_checks.py` tests that behaviour with a fake engine. On 4 cores the whole script takes about an hour and a half and under 4 GiB of memory.

The engine checks itself at start: the column layout of `W_down` and the 64-row coarse pass are compared with scalar references, and it stops if they differ.

| Switch | What it turns on |
|---|---|
| `--mode skipdown` | dead columns of `W_down` are not read |
| `--head two2 --cand-frac 0.02` | two-pass output layer, about 2% of the rows recomputed exactly |
| `--abort 0.5` | early termination with a threshold of `−0.5 σ_j` |

## Check the stored results

```bash
python3 check_results.py
```

This recomputes the speeds, losses, phase times and byte estimates of this note from the files in `results/`, with the standard library only. It fails if the four-core reproduction does not match the recorded run sequence by sequence.

## Files

| File | What it is |
|---|---|
| `ffn_skip_engine.cpp`, `CMakeLists.txt` | the engine. The source is the one that was measured, apart from its file name and three comment lines at its top |
| `make_tokens.py` | builds the evaluation and calibration token files of the recorded runs |
| `run_checks.sh`, `test_run_checks.py` | calibration, speed and loss runs with the arguments of the recorded runs, and a test of the script itself |
| `check_results.py` | recomputes the numbers of this note from the stored files |
| `figures/` | the two figures and the script that draws them from the stored files |
| `recorded/measurement_script_archive.py.txt` | the script that produced the recorded numbers on the first server, kept as text for reference. Do not run it: it is tied to the rented machine |
| [`results/`](results/README.md) | recorded result files of the three servers, the reproduction on 4 cores, a map from each claim to its file, and a correction to the byte counts stored in two of the files |

## Limits

- **One model family.** The skips rely on an activation that gives exact zeros. Models with SiLU or GELU feed-forward layers do not have them.
- **One model measured.** Minitron-4B-Base, one quantisation, 16,384 evaluation tokens. Loss is next-token loss; we did not measure accuracy on tasks.
- **Benchmarked on x86 with AVX-512.** The source also has paths without AVX-512; we have no speed or loss figures for those builds.
- **The two paths of the second matrix are not bit-identical.** The dense path quantises the activations to 8 bits before the product, as llama.cpp does; the column path keeps them in float.
- **Not a server.** One sequence, greedy decoding, no batching, no sampling.
- **Speed depends on the machine.** Three rented servers and one small virtual machine; the first two servers have medians of six rounds without intervals.
- **The baseline moves too.** On the first server llama.cpp was measured twice on the same file in one session: 32.7 and 35.3 tokens per second.

Licence: MIT. `ggml` is a separate MIT-licensed library and is not copied here.

*Archived at Zenodo. Version 0.1: [doi:10.5281/zenodo.25793571](https://doi.org/10.5281/zenodo.25793571). All versions: [doi:10.5281/zenodo.25793570](https://doi.org/10.5281/zenodo.25793570).*

*Written with AI coding assistants (Claude, Codex, Gemini): they wrote the engine, ran the experiments and drafted this text under the author's direction. The author is responsible for the claims.*
