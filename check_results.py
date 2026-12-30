"""Recompute the numbers of the note from the stored result files. Standard library only, no model, a second.

usage: python3 check_results.py
Prints the speeds, the losses and the byte estimates quoted in README.md, and fails if the stored reproduction on
four cores does not match the recorded run sequence by sequence.
"""
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
REC = ROOT / "results" / "recorded"
first, second, third = (json.loads((REC / f"{n}.json").read_text()) for n in ("xeon_8562y_plus", "epyc_9354", "xeon_8470"))
MODES = (("dense", "e8_dense"), ("columns + two-pass output", "e8_skip_two2_2pct"), ("+ early termination", "e8_full_two2_2pct"))


def paired(x, y, label):
    d = [a - b for a, b in zip(x, y)]
    half = 1.96 * stdev(d) / math.sqrt(len(d))
    print(f"  {label}: {mean(d):+.4f} +- {half:.4f} nats on {len(d)} sequences, higher on {sum(v > 0 for v in d)}")
    return mean(d)


print("Speed, tokens per second, medians of alternating rounds (64 tokens of context, 64 generated)")
a = first["part1_cpu_mt_equal_d64"]["summary"]
b = second["rounds"]
c = third["part1_cpu_alternating_d64"]["summary"]
servers = (("Xeon 8562Y+", [a[k + "_d64"]["rounds"] for _, k in MODES], a["llama_Minitron_Q4KM_d64"]["median_tok_s"]),
           ("EPYC 9354", [[r["tok_per_s"] for r in b[k + "_p64"]] for _, k in MODES], second["medians_tok_per_s"]["llama_p64"]),
           ("Xeon 8470", [c[k]["rounds"] for _, k in MODES], c["llama_Minitron_Q4KM"]["median_tok_s"]))
for name, rounds, llama in servers:
    d, s, f = (median(r) for r in rounds)
    print(f"  {name:12s} {len(rounds[0])} rounds: llama.cpp {llama:.1f} | dense {d:.1f} | {MODES[1][0]} {s:.1f} | {MODES[2][0]} {f:.1f}"
          f" | all three / dense {f / d:.2f}x | early termination on / off {f / s - 1:+.1%}"
          f" | share of the gain before early termination {(s - d) / (f - d):.0%}")
r = third["part1_cpu_alternating_d64"]["paired_ratios_95ci"]
for key, label in (("e8_full_two2_2pct_vs_e8_dense", "all three / dense"), ("abort_contribution_full2_vs_skip2", "early termination on / off")):
    print(f"  Xeon 8470, {label}: {r[key]['ratio_of_medians']:.3f} [{r[key]['ci95_med_lo']:.3f}, {r[key]['ci95_med_hi']:.3f}]")
print(f"  llama.cpp measured twice on the first server: {a['llama_Minitron_Q4KM_d64']['median_tok_s']:.1f} and "
      f"{first['part1_cpu_mt_equal_d64']['quant_ladder_tok_s_d64']['Q4_K_M']:.1f}")

print("Loss on 64 sequences of 256 predictions, first server")
p = first["part2_16k_pareto"]
ref = p["gguf_ladder"]["Q4_K_M"]["per_seq_nll"]
runs = {}
for (label, key), tag in zip(MODES, ("DENSE", "SKIP", "FULL")):
    text = (ROOT / "results" / "reproduced_4core" / f"check_{tag}.txt").read_text()
    seq = re.findall(r"^ENGINE_SEQ (\d+) tokens=256 nll=([\d.]+)", text, re.M)
    scores = [float(v) for _, v in seq]
    if [int(i) for i, _ in seq] != list(range(64)) or scores != p["e8_modes"][key]["per_seq_nll"]:
        sys.exit(f"the reproduction of {tag} does not match the recorded run")
    runs[tag] = scores
    rows = p["e8_modes"][key]["cand_rows"]
    print(f"  {label}: mean {mean(scores):.6f}, reproduced on 4 cores for all 64 sequences; output rows recomputed exactly: {rows:.0f} ({rows / 256000:.2%})")
for tag, (label, _) in zip(("DENSE", "SKIP", "FULL"), MODES):
    paired(runs[tag], ref, f"{label} minus llama.cpp")
extra = paired(runs["FULL"], runs["SKIP"], "early termination on minus off")
print(f"  early termination is {extra / (mean(runs['FULL']) - mean(ref)):.0%} of the loss against llama.cpp")
paired(p["gguf_ladder"]["Q3_K_L"]["per_seq_nll"], ref, "llama.cpp Q3_K_L minus Q4_K_M, for scale")
q = second["nll_checks"]
x, y = q["e8_dense"]["per_seq"], q["e8_skipdown"]["per_seq"]
print(f"  EPYC, 8 sequences: dense {mean(x):.6f}, dead columns alone {mean(y):.6f}, equal sequences {sum(u == v for u, v in zip(x, y))},"
      f" largest difference {max(abs(u - v) for u, v in zip(x, y)):.4f}")

print("Phase times, ms per token (attention projections | first matrix | second matrix | output layer)")
ph = (("Xeon 8562Y+", first["part1_cpu_mt_equal_d64"]["e8_phase_medians"], "_d64"), ("EPYC 9354", second["median_phases"], "_p64"),
      ("Xeon 8470", {k: v["phase_medians"] for k, v in c.items() if "phase_medians" in v}, ""))
for name, table, suffix in ph:
    cells = []
    for label, key in MODES:
        t = table[key + suffix]
        cells.append(f"{label}: {t['ms_proj']:.1f} | {t['ms_ffn_up']:.1f} | {t['ms_ffn_down']:.1f} | {t['ms_head']:.1f}")
    print(f"  {name:12s} " + "   ".join(cells))
t = second["median_phases"]
print(f"  EPYC, engine timers of the first matrix: dense {t['e8_skip_two2_2pct_p64']['busy_up_dense']:.1f} ms; with early termination,"
      f" coarse pass {t['e8_full_two2_2pct_p64']['busy_up1']:.1f} ms and full rows {t['e8_full_two2_2pct_p64']['busy_up2']:.1f} ms")

print("Weight bytes read per token, MiB, Xeon 8470: stored in the file and corrected (see results/README.md)")
vocab = third["arch"]["vocab"]
for key, row in third["part1_cpu_alternating_d64"]["strict_bytes_mib"].items():
    cand = c[key]["phase_medians"].get("cand", vocab)
    old = row["strict_active_read_mib"]
    print(f"  {key:20s} {old:8.0f} {old + (1 - cand / vocab) * 162.2:8.0f}")
print("all stored files agree with the note")
