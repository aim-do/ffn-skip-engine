"""Token files for the engine: the evaluation set and the calibration set of the recorded run.

Evaluation: 64 sequences of 257 tokens, 32 from the C4 validation split and 32 from the WikiText-2 test split
(256 scored predictions each, 16,384 in all). Calibration: two sequences of 1,024 tokens from the training splits.
The files are binary: int32 number of sequences, then for every sequence int32 length and int32 token ids.

usage: make_tokens.py TOKENIZER.json C4_VALIDATION.json.gz WT2_TEST.parquet C4_TRAIN.json.gz WT2_TRAIN.parquet EVAL_OUT.bin CAL_OUT.bin
  C4 files:   allenai/c4, en/c4-validation.00000-of-00008.json.gz and en/c4-train.00000-of-01024.json.gz
              (the first megabytes of the training file are enough)
  WikiText-2: Salesforce/wikitext, wikitext-2-raw-v1, test and train parquet files
Also prints the architecture arguments of the engine when a model CONFIG.json is given as the eighth argument.
"""
import gzip
import json
import struct
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer

tok_path, c4_val, wt_test, c4_train, wt_train, eval_out, cal_out = sys.argv[1:8]
tok = Tokenizer.from_file(tok_path)
enc = lambda text: tok.encode(text + "\n", add_special_tokens=False).ids


def wikitext_ids(path, need):
    ids = []
    for text in pq.read_table(path).column("text").to_pylist():
        if text.strip():
            ids.extend(enc(text))
        if len(ids) >= need:
            break
    return ids


def c4_ids(path, need):
    ids = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        try:
            for line in f:
                text = json.loads(line).get("text", "").strip()
                if len(text) > 300:
                    ids.extend(enc(text))
                if len(ids) >= need:
                    break
        except EOFError:                      # a truncated download is fine once enough text has been read
            pass
    assert len(ids) >= need, f"{path}: only {len(ids)} tokens, {need} needed"
    return ids


def write(path, seqs):
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(seqs)))
        for s in seqs:
            f.write(struct.pack("<i", len(s)))
            f.write(struct.pack(f"<{len(s)}i", *s))


n_each, seq = 32, 257
need = n_each * seq + 512
wt, c4 = wikitext_ids(wt_test, need), c4_ids(c4_val, need)
write(eval_out, [c4[i * seq:(i + 1) * seq] for i in range(n_each)] + [wt[i * seq:(i + 1) * seq] for i in range(n_each)])
write(cal_out, [c4_ids(c4_train, 1200)[:1024], wikitext_ids(wt_train, 1200)[:1024]])
print(f"evaluation: {2 * n_each} sequences of {seq} tokens -> {eval_out};  calibration: 2 sequences of 1024 tokens -> {cal_out}")
if len(sys.argv) > 8:
    c = json.load(open(sys.argv[8]))
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    print(f"--layers {c['num_hidden_layers']} --d {c['hidden_size']} --ff {c['intermediate_size']} --heads {c['num_attention_heads']} "
          f"--kv {c['num_key_value_heads']} --hd {hd} --rot {round(hd * float(c.get('partial_rotary_factor', 1.0)))} --vocab {c['vocab_size']} "
          f"--eps {c.get('norm_eps', c.get('rms_norm_eps', 1e-5))} --theta {c.get('rope_theta', 10000.0)}")
