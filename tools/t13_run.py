"""Learning/sensitivity run (NOT pre-registered as a candidate): T1, T3, T6 with a fixed 1:3 stop/target.
Same entries and initial stops as research/T_technical_preregistration.md; target = 3R; close-based exits and trailing
removed; max hold 30 H4 bars (primary) or 90 (info).  usage: python tools/t13_run.py DATA_DIR OUT_DIR MAX_HOLD"""
import dataclasses, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech
import t_run

data, outd, mh = sys.argv[1], sys.argv[2], int(sys.argv[3])
_orig_spec, _rs, _rr = tech.make_spec, tech.run_strategy, tech.run_random

def spec13(name, b):
    sp = _orig_spec(name, b)
    F = np.zeros(len(b.h4), bool)
    return dataclasses.replace(sp, exit_long=F, exit_short=F, trail_mode=0, k_trail=0.0, target_r=3.0)

tech.make_spec = spec13
tech.run_strategy = lambda *a: _rs(*a, mh)
tech.run_random = lambda *a: _rr(*a, mh)
t_run.STRATS = ["T1", "T3", "T6"]
t_run.main(data, outd)
