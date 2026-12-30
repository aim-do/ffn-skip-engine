# Result files

Every number in the [note](../README.md) comes from a file in this folder, with one exception: the measurements on Recurloop in the section [Would this help a looped model?](../README.md#would-this-help-a-looped-model), whose scripts and files are in the [repository of the companion note](https://github.com/aim-do/recurloop-inference-audit/blob/main/results/README.md).

`python3 check_results.py`, from the repository root, recomputes the numbers of the note from these files.

| Claim | File and key |
|---|---|
| Speeds on the three servers | `recorded/xeon_8562y_plus.json`, key `part1_cpu_mt_equal_d64/summary`; `recorded/epyc_9354.json`, keys `medians_tok_per_s` and `rounds`; `recorded/xeon_8470.json`, key `part1_cpu_alternating_d64/summary` |
| Intervals on the third server | `recorded/xeon_8470.json`, key `part1_cpu_alternating_d64/paired_ratios_95ci` |
| Loss of the three modes and of llama.cpp, per sequence; llama.cpp down the quantisation ladder | `recorded/xeon_8562y_plus.json`, key `part2_16k_pareto` |
| Dense and column-skipping paths on eight sequences | `recorded/epyc_9354.json`, keys `nll_checks/e8_dense` and `nll_checks/e8_skipdown` |
| Phase times | `recorded/xeon_8562y_plus.json`, key `part1_cpu_mt_equal_d64/e8_phase_medians`; `recorded/epyc_9354.json`, key `median_phases`; `recorded/xeon_8470.json`, key `part1_cpu_alternating_d64/summary/*/phase_medians` |
| llama.cpp measured twice on the first server | `recorded/xeon_8562y_plus.json`, keys `part1_cpu_mt_equal_d64/summary/llama_Minitron_Q4KM_d64` and `part1_cpu_mt_equal_d64/quant_ladder_tok_s_d64/Q4_K_M` |
| The engine rebuilt and re-run from this repository | `reproduced_4core/`, written by `run_checks.sh` |
| Peak memory | `reproduced_4core/peak_memory.txt` |

## Names in the files

Keys that begin with `e8_` are the modes of the engine: `e8_dense`, `e8_skipdown` (dead columns), `e8_skip_two2_2pct` (dead columns and the two-pass output layer), `e8_full_two2_2pct` (all three). `s1` or `s1_pass` is the share of rows of the first matrix read in full, `live` the share of units that are not zero, `cand` the number of output rows recomputed exactly.

The recorded files also hold parts that the note does not use: other models in llama.cpp, accuracy on six benchmarks and a second model, both in a PyTorch emulation that is not the engine.

## A correction to the byte counts in two files

The weight bytes read per token that are stored in `recorded/xeon_8562y_plus.json` (`bytes/active_read_mib_*`) and `recorded/xeon_8470.json` (`strict_bytes_mib`) are too low for the modes with the two-pass output layer. The counting code matched the 32 attention output matrices by a substring and booked them with the output layer, so all but the recomputed share of them dropped out. The corrected value adds `(1 − f) × 162.2 MiB`, where 162.2 MiB is the size of those matrices in Q4_K and `f` the share of output rows recomputed exactly, about 2%. The note uses the corrected values:

| Mode, Xeon 8470 | Stored in the file, MiB per token | Corrected |
|---|---:|---:|
| Dense | 2,145 | 2,145 |
| Dead columns | 1,676 | 1,676 |
| + two-pass output layer | 1,103 | 1,262 |
| + early termination | 878 | 1,037 |

The files themselves are kept as they were written. The same correction applies to the first server: 1,115 → 1,274 and 905 → 1,064.

## Files

- `recorded/` — result files of the three recorded runs of 3 December 2026, as written by the measurement scripts and renamed after their servers.
- `reproduced_4core/` — output of `run_checks.sh` on a 4-core Xeon at 2.1 GHz: calibration logs, three alternating speed rounds (`bench.txt`) and the loss of every sequence in the three modes (`check_*.txt`).
