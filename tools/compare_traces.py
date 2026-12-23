#!/usr/bin/env python
"""Compare two traces of tools/scripted_drive.py: the same plans, the same trajectory, the same score?

    python tools/compare_traces.py runs/parity/drive_gym/trace.json runs/parity/garage/trace.json

Per step it compares the call's time, the ego pose (to --tol m and rad), the plan sent and the DriveResponse sent
(SHA-1); then the number of steps and alpasim_score. Exit code 0 if they agree.
"""

import argparse
import json
import math
import sys

import numpy as np


def _pose_diff(a, b) -> float:
    dx = abs(float(a[0]) - float(b[0]))
    dy = abs(float(a[1]) - float(b[1]))
    dyaw = abs(math.atan2(math.sin(float(a[2]) - float(b[2])), math.cos(float(a[2]) - float(b[2]))))
    return max(dx, dy, dyaw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=float, default=1e-6, help="pose tolerance (m, rad); default 1e-6")
    args = ap.parse_args(argv)
    with open(args.a) as fa, open(args.b) as fb:
        a, b = json.load(fa), json.load(fb)
    sa, sb = a["steps"], b["steps"]
    ok = len(sa) > 0 and len(sb) > 0
    first_diff = None
    max_pose = 0.0
    same_resp = 0
    for k, (x, y) in enumerate(zip(sa, sb)):
        d = _pose_diff(x["ego_pose"], y["ego_pose"])
        max_pose = max(max_pose, d)
        same_resp += x["response_sha1"] == y["response_sha1"]
        same_plan = ("plan" not in x and "plan" not in y) or (
            "plan" in x and "plan" in y and np.allclose(x["plan"], y["plan"], rtol=0.0, atol=args.tol)
        )
        if first_diff is None and (x["time_now_us"] != y["time_now_us"] or d > args.tol
                                   or not same_plan or x["response_sha1"] != y["response_sha1"]):
            first_diff = k
    print(f"steps:        {len(sa)} vs {len(sb)}")
    print(f"same reply:   {same_resp} of {min(len(sa), len(sb))} steps (DriveResponse SHA-1)")
    print(f"max |pose|:   {max_pose:.3g}")
    if first_diff is not None:
        x, y = sa[first_diff], sb[first_diff]
        print(f"first difference at step {first_diff}: t {x['time_now_us']} vs {y['time_now_us']}, "
              f"pose {x['ego_pose']} vs {y['ego_pose']}")
        ok = False
    ma, mb = a.get("metrics", {}), b.get("metrics", {})
    print(f"alpasim_score: {ma.get('alpasim_score')} vs {mb.get('alpasim_score')}")
    print(f"failure:       {ma.get('alpasim_failure')!r} vs {mb.get('alpasim_failure')!r}")
    has_scores = "alpasim_score" in ma and "alpasim_score" in mb
    ok &= (len(sa) == len(sb) and has_scores
           and ma["alpasim_score"] == mb["alpasim_score"]
           and ma.get("alpasim_failure") == mb.get("alpasim_failure"))
    print("PARITY_OK" if ok else "PARITY_DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
