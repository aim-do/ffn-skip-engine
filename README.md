# How early can we skip a feed-forward row?

*Aliaksandr Kamovich, Ultimamind SRL. December 2026.*

A CPU engine for models whose feed-forward layers use a squared ReLU, measured on Minitron-4B-Base. It is a companion to [our note on Recurloop's cache](https://github.com/aim-do/recurloop-inference-audit/blob/main/docs/recurloop.md): after the cache, a decoding step is mostly weights, and this is what we tried on the weights.

On Minitron-4B, 86% of the hidden units of a feed-forward layer are exactly zero on our evaluation text. That makes the second matrix of the layer easy to speed up: once a unit is known to be zero, its whole column can be skipped. The awkward part is the first matrix. To learn that a unit is zero, we have already multiplied its row.

Can the decision be made before the row is read in full?

## The rule

A feed-forward layer computes `u = W_up · x`, then `a = max(u, 0)²`, then `y = W_down · a`. In a Q4_K GGUF file every weight is a 4-bit code with a scale and an offset per block.

1. **A coarse value from the top bit.** Keep the most significant bit of each 4-bit code of `W_up`, together with the block scales and offsets the file already has, and compute a coarse value `c_j` of `u_j` for every unit. The engine packs these bits once at start, 64 rows side by side, so one pass over a cache line serves 64 units.
2. **A threshold for every unit.** On 2,048 calibration tokens, record for each unit the root-mean-square error `σ_j` of its coarse value against the exact one. No retraining.
3. **The decision.** If `c_j < −0.5 σ_j`, the unit is declared dead: the rest of its row is not read, and neither is its column in `W_down`. Otherwise the row product is computed in full from the stored codes.

On the evaluation set 23% of the rows needed the full read. The share of live units went from 14.0% to 11.9%: some units with a small positive value are cut, and that is where the loss comes from.

**This rule is our own idea.** We did not find it published, though each of its parts has a precedent:

- deciding from the most significant bits before computing the rest: PredictiveNet (Lin et al., 2017) and Prediction Based Execution (Song et al., 2018), which we know through later papers, and a patent of TSMC, US 12,675,548;
- a threshold for every output channel, chosen on data: SnaPEA (Akhlaghi et al., 2018), for convolutional networks;
- thresholds from the statistics of partial sums, without retraining: [de Saint-Germain et al.](https://arxiv.org/abs/2608.06177), [ExPrune](https://arxiv.org/abs/2506.02210);
- bit planes from the most significant one down, with a learned threshold: [BitFair](https://arxiv.org/abs/2607.05445);
- predicting the dead units of a ReLU language model from the signs of inputs and weights, and skipping both matrices: [SparseInfer](https://arxiv.org/abs/2411.12692); for convolutional networks, SeerNet (Cao et al., 2019);
- early termination by bit planes for attention in hardware: [BitStopper](https://arxiv.org/abs/2512.06457), [PADE](https://arxiv.org/abs/2512.14322), [MCBP](https://arxiv.org/abs/2509.10372).

What we have not seen is the combination: the predictor is a bit plane of the same stored block-quantised codes with the file's own scales, each unit's threshold comes from the error statistics of that unit, and it runs on an unmodified GGUF file on a CPU.

The engine has two more tricks, and they are not ours. `W_down` is stored a second time by columns, so that the columns of dead units are simply not read; this is exact, and column storage for sparse activations in quantised formats is [SpQt](https://arxiv.org/abs/2511.04477). The output layer is scored by a 2-bit sketch of all 256,000 rows, and the best 2% are recomputed exactly; a cheap first pass over the output layer is [HiRE](https://arxiv.org/abs/2402.09360).

## What it bought

Minitron-4B-Base in Q4_K_M on three rented servers, tokens per second, 64 tokens of context and 64 generated:

| Step | Xeon 8562Y+, 13 threads | EPYC 9354, 13 threads | Xeon 8470, 22 threads | Loss vs. llama.cpp, nats |
|---|---:|---:|---:|---:|
| llama.cpp, same file | 32.7 | 21.3 | 45.1 | 0 |
| Engine, dense | 35.8 | 21.6 | 51.3 | +0.0006 ± 0.0009 |
| + dead columns | — | 24.8 | 55.0 | as dense |
| + two-pass output layer | 51.3 | 30.6 | 66.3 | +0.0039 ± 0.0018 |
| + early termination | 55.1 | 33.6 | 67.2 | +0.0144 ± 0.0038 |
| All three against the dense engine | 1.54x | 1.56x | 1.31x [1.21, 1.41] | |
| Adding early termination to the row above it | +7% | +10% | +1% [−5%, +7%] | +0.0104 ± 0.0036 |

Medians of alternating rounds, six on the first two servers and eight on the third, which is the only one with an interval. llama.cpp and the engine ran with the same number of threads. On the two Xeons both were pinned to one NUMA node; on the EPYC the engine used the best setting of a small sweep over scheduling and pinning. Loss is the next-token loss on 64 sequences of 256 tokens, half C4 and half WikiText-2, on the first server; ± is the 95% interval over sequences.

Most of the speed comes from the two tricks that are not ours. Our rule adds between nothing and a tenth, and it is the expensive one in loss: 0.0104 of the 0.0144 nats, worse on 55 of the 64 sequences. For scale, on the same sequences llama.cpp loses 0.021 nats when the file is taken one step down the quantisation ladder, from Q4_K_M to Q3_K_L.

**On the Xeon 8470 we would leave the rule off.** On the other two servers it buys 7–10% for those 0.01 nats, and that is a choice for whoever runs it.

Why so little, when three quarters of the rows are no longer read in full? The engine's phase timers show it. On the EPYC they charge 9.1 ms per token to a dense pass over `W_up`. With the rule they charge 2.9 ms to the coarse pass over all rows and 3.7 ms to the full products of the rows that survive. In wall time the first matrix went from 9.6 to 7.1 ms; on the two Xeons, from 6.0 to 4.7 and from 4.0 to 3.5. Meanwhile the attention projections, which nothing here touches, take 4 to 11 ms.

Two more numbers, to keep the picture honest:

- **Weight bytes read per token, by our byte model:** 2,145 MiB dense, 1,676 with dead columns, 1,262 with the two-pass output layer, 1,037 with early termination, about half. This counts logical reads of weights. It is not memory traffic, and it is not memory use: peak memory *rises* from 2.6 to 3.6 GiB, because the column copy, the bit planes and the sketch are held next to the file.
- **Rebuilt from this repository on a 4-core Xeon,** the engine gives the recorded loss of every one of the 64 sequences to the last printed digit in all three modes, and 7.2, 12.2 and 13.4 tokens per second.

## Would this help a looped model?

We have not run it on one: the engine does not run Recurloop. What we have is a measurement and an estimate.

**Measured on Recurloop-1.3B.** One WikiText-2 passage, 64 decoded tokens after a 512-token prompt, second pass of each token. The scripts and result files of the Recurloop measurements are in the [repository of the cache note](https://github.com/aim-do/recurloop-inference-audit/blob/main/results/README.md).

| Stage | Units at exact zero |
|---|---:|
| Prelude | 95.7% |
| Core, per loop | 83.0% |
| Coda | 87.0% |

Adjacent loops of one token activate nearly the same units (Jaccard 0.85); over all eight loops a token touches 25% of them.

**Estimated.** The six matrices of a Recurloop block fall into three equal groups: attention projections, `W_up`, `W_down`. With the shares above:

- **Skipping dead columns of `W_down` is exact** and would remove 28% of the weight bytes of a core block: 1.4x over the block matrices of the model.
- **The upper bound,** if `W_up` could also be skipped for every unit that ends at zero, is 2.3x. The rule above recovers part of that, at a cost in loss.
- **The attention projections are the floor:** a third of the bytes stays. Published ways to shrink them all need training: an identity in place of the query matrix ([Karbevski et al.](https://arxiv.org/abs/2510.23912)), a Walsh–Hadamard transform in place of the output matrix ([Aggarwal et al.](https://arxiv.org/abs/2603.08343)), experts in the value and output projections ([SwitchHead](https://arxiv.org/abs/2312.07987), applied to a shared-layer model in [MoEUT](https://arxiv.org/abs/2405.16039)). If the first two held on such a model with the same sparsity, the two estimates would become 1.8x and 3.7x.

Three things make these numbers softer than they look. The two passes of a Recurloop token share one matrix product, so a column is read if either pass needs it: on Recurloop-113M the active share of the core rises from 21–22% for one pass to 26% for the pair, and to 54% for three sequences decoded together. The estimate leaves out the output layer. And on a GPU none of this has worked for us: our naive sparse and 4-bit kernels were 5–34 times slower than the stock ones at this model size.

## Build and run

The engine is research code: one C++ file, x86 with AVX-512 only, one sequence at a time, greedy decoding. It links against `ggml` from llama.cpp; the recorded runs used commit `483cab3`.

```bash
git clone https://github.com/aim-do/ffn-skip-engine && cd ffn-skip-engine
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 483cab3dd913fffcce1ce86edeb3617a7672936f
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_DIR=$PWD/llama.cpp/ggml
cmake --build build --target ffn_skip_engine

# model: bartowski/Minitron-4B-Base-GGUF, file Minitron-4B-Base-Q4_K_M.gguf (2.7 GB)
# tokenizer and config: nvidia/Minitron-4B-Base, files tokenizer.json and config.json
# text: allenai/c4 (en/c4-validation.00000-of-00008.json.gz, en/c4-train.00000-of-01024.json.gz)
#       and Salesforce/wikitext, wikitext-2-raw-v1 (test and train parquet files)
python3 make_tokens.py tokenizer.json c4-validation.00000-of-00008.json.gz wt2_test.parquet \
    c4-train.00000-of-01024.json.gz wt2_train.parquet eval_16k.bin cal_2k.bin config.json
./run_checks.sh build/ffn_skip_engine Minitron-4B-Base-Q4_K_M.gguf eval_16k.bin cal_2k.bin out 4
```

`make_tokens.py` needs `tokenizers` and `pyarrow`; it prints the architecture arguments that `run_checks.sh` passes to the engine. `run_checks.sh` calibrates the thresholds and the output sketch, measures speed in three alternating rounds and then the loss on 16,384 predictions in each of the three modes. It refuses to write into a folder that already has results. On 4 cores the whole script takes about an hour and a half and under 4 GiB of memory.

The engine checks itself at start: the column layout of `W_down` and the 64-row coarse pass are compared with scalar references, and it stops if they differ.

| Switch | What it turns on |
|---|---|
| `--mode skipdown` | dead columns of `W_down` are not read |
| `--head two2 --cand-frac 0.02` | two-pass output layer, 2% of the rows recomputed exactly |
| `--abort 0.5` | early termination with `α = 0.5` |

## Files

| File | What it is |
|---|---|
| `ffn_skip_engine.cpp`, `CMakeLists.txt` | the engine. The source is the one that was measured, apart from its file name and the comment lines at its top |
| `make_tokens.py` | builds the evaluation and calibration token files of the recorded runs |
| `run_checks.sh` | calibration, speed and loss runs with the arguments of the recorded runs |
| `recorded/measurement_script_archive.py.txt` | the script that produced the recorded numbers on the first server, kept as text for reference. Do not run it: it is tied to the rented machine |
| [`results/`](results/README.md) | recorded result files of the three servers, the reproduction on 4 cores, a map from each claim to its file, and a correction to the byte counts stored in two of the files |

## Limits

- **One model family.** The skips rely on an activation that gives exact zeros. Models with SiLU or GELU feed-forward layers do not have them.
- **x86 with AVX-512 only.** There is no fallback path for the 64-row passes.
- **One model measured.** Minitron-4B-Base, one quantisation, 16,384 evaluation tokens.
- **Not a server.** One sequence, greedy decoding, no batching, no sampling.
- **Speed depends on the machine.** Three rented servers and one small virtual machine; the first two servers have medians of six rounds without intervals. The ratio follows memory bandwidth and thread count.
- **The baseline moves too.** On the first server llama.cpp was measured twice on the same file in one session: 32.7 and 35.3 tokens per second.

Licence: MIT. `ggml` is a separate MIT-licensed library and is not copied here.

*Written with AI coding assistants (Claude, Codex, Gemini): they wrote the engine, ran the experiments and drafted this text under the author's direction. The author is responsible for the claims.*
