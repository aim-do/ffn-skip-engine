"""Test of run_checks.sh with a fake engine. No model, no download, a few seconds.

usage: python3 test_run_checks.py
The fake engine prints what the real one prints, or fails in one of four ways. The script must finish with "done"
only for the two complete runs, and must never write into a folder that already holds results.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUB = """#!/bin/bash
set -eu
if [[ $2 != "$MODEL" ]]; then exit 70; fi
case " $* " in
    *" --cal-n 64 "*) [[ $CASE == no_calibration ]] || echo 'ENGINE head selfcheck=ok bpw=2 c=1.08617 b=-0.03420' ;;
    *" --abort-save "*) echo 'ENGINE abort64 selfcheck=ok' ;;
    *" --task bench "*)
        if [[ $CASE == failed_bench ]]; then exit 23; fi
        echo 'ENGINE_BENCH mode=dummy n_prompt=64 n_gen=64' ;;
    *" --task check "*)
        echo 'ENGINE_SEQ 0 tokens=256 nll=2.500000'
        if [[ $CASE == failed_check ]]; then exit 24; fi
        if [[ $CASE == truncated ]]; then exit 0; fi
        for ((i = 1; i < 64; i++)); do echo "ENGINE_SEQ $i tokens=256 nll=2.500000"; done
        echo 'ENGINE_CHECK mode=dummy tokens=16384 mean_nll=2.500000 seconds=1.0' ;;
    *) exit 25 ;;
esac
"""
CASES = ("complete", "spaces", "failed_bench", "failed_check", "truncated", "no_calibration", "existing")
failures = 0
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    engine = root / "fake engine"
    engine.write_text(STUB)
    engine.chmod(0o755)
    for case in CASES:
        model = "file name.gguf" if case == "spaces" else "file.gguf"
        out = root / ("out " + case)
        if case == "existing":
            out.mkdir()
            (out / "bench.txt").write_text("keep")
        proc = subprocess.run(["bash", str(HERE / "run_checks.sh"), str(engine), model, "eval.bin", "cal.bin", str(out), "4"],
                              cwd=tmp, env=dict(os.environ, CASE=case, MODEL=model), text=True, capture_output=True, timeout=60)
        done = "done " in proc.stdout
        want = case in ("complete", "spaces")
        ok = (proc.returncode == 0) == done == want
        if want and ok:
            ok = len((out / "bench.txt").read_text().splitlines()) == 9 and all(
                len((out / f"check_{k}.txt").read_text().splitlines()) == 65 for k in ("DENSE", "SKIP", "FULL"))
        if case == "existing":
            ok = ok and (out / "bench.txt").read_text() == "keep"
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {case:15s} exit {proc.returncode:3d}  printed done: {done}")
sys.exit(1 if failures else 0)
