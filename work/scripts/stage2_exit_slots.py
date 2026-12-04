#!/usr/bin/env python3 -I
"""J17 exit-slot optical energy balance, stage 2.

For every co-located field bag (thin/deep, 6 each):
  * inspect each channel's own dark and full calibration boxes (uniform -> 0/1)
  * calibrate each native reading, apply +/-0.0025, clip to [0,1]
  * missing channel cells keep the full [0,1] interval (never zeroed)
  * solve the certified feasible power polytope per guarded cell under
        D + S = U,  U + B + A = I,  A >= 0
    by exact vertex enumeration in the four free variables (D, S, B, I)
  * report certified S/I and A/I ranges, a positive lower bound on I,
    equal-weight whole-window average ranges, and accept/reject/pending
      accept : certified average upper bound <= limit for both metrics
      reject : certified average lower bound > limit, or any contradiction
      pending: the certified average interval straddles the limit
"""
import glob
import hashlib
import itertools
import json
import os
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np
from PIL import Image

EXTRACT = "/workspace/work/extract"
CHANNELS = ("I", "D", "S", "U", "B")
EPS = 0.0025
SCATTER_LIMIT = 0.18
ABSORBED_LIMIT = 0.24
WINDOW_ROWS = range(4, 8)     # inclusive rows 4..7
WINDOW_COLS = range(5, 12)    # inclusive cols 5..11  -> 4x7 = 28 cells
TOL = 1e-10


def load_bag(folder):
    coupon = json.load(open(os.path.join(folder, "coupon.json"), encoding="utf-8"))
    xy = coupon["calibration_dark_and_full_inclusive_native_xyxy"]
    dx0, dy0, dx1, dy1 = xy["dark"]
    fx0, fy0, fx1, fy1 = xy["full"]
    channels = {}
    box_report = {}
    inventory_ok = True
    for ch in CHANNELS:
        native = np.asarray(Image.open(os.path.join(folder, f"{ch}-native.png"))).astype(float)
        support = np.asarray(Image.open(os.path.join(folder, f"{ch}-support.png"))).astype(bool)
        dark_cells = native[dy0:dy1, dx0:dx1]
        full_cells = native[fy0:fy1, fx0:fx1]
        dark_uniform = bool(np.all(dark_cells == dark_cells.flat[0]))
        full_uniform = bool(np.all(full_cells == full_cells.flat[0]))
        box_report[ch] = {
            "dark_raw": float(dark_cells.flat[0]), "dark_uniform": dark_uniform,
            "full_raw": float(full_cells.flat[0]), "full_uniform": full_uniform,
        }
        dark = dark_cells.flat[0]
        full = full_cells.flat[0]
        calibrated = (native - dark) / (full - dark)
        channels[ch] = {"cal": calibrated, "support": support}
        # exact member inventory
        name = f"{ch}-native.png"
        digest = hashlib.sha256(open(os.path.join(folder, name), "rb").read()).hexdigest()
        if coupon["original_inventory"].get(name) != digest:
            inventory_ok = False
    return coupon, channels, box_report, inventory_ok


def cell_interval(channels, ch, r, c):
    """Certified [lo, hi] power interval for one guarded cell."""
    if not channels[ch]["support"][r, c]:
        return 0.0, 1.0, False
    value = float(channels[ch]["cal"][r, c])
    return max(0.0, value - EPS), min(1.0, value + EPS), True


def feasible_vertices(d0, d1, s0, s1, b0, b1, i0, i1, u0, u1, a0, a1):
    """Vertices of (D,S,B,I) box intersect u0<=D+S<=u1, a0<=I-D-S-B<=a1."""
    bounds = ((d0, d1), (s0, s1), (b0, b1), (i0, i1))
    # rows: D+S<=u1, -(D+S)<=-u0, I-D-S-B<=a1, -(I-D-S-B)<=-a0
    extra = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0, -1.0],
    ])
    rhs = np.array([u1, -u0, a1, -a0])
    box_faces = []  # (matrix row, rhs) for x_j = lo/hi
    for j, (lo, hi) in enumerate(bounds):
        e = np.zeros(4)
        e[j] = 1.0
        box_faces.append((e.copy(), float(hi)))
        box_faces.append((-e.copy(), -float(lo)))
    candidates = []

    def add_point(x):
        if x is None:
            return
        if any(x[j] < bounds[j][0] - 1e-9 or x[j] > bounds[j][1] + 1e-9 for j in range(4)):
            return
        if np.any(extra @ x - rhs > 1e-9):
            return
        candidates.append(np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds]))

    # all 16 box vertices
    for corner in itertools.product(*bounds):
        add_point(np.array(corner, dtype=float))
    # intersections of 4 independent active faces (8 box faces + 4 extra)
    faces = box_faces + [(extra[k].copy(), float(rhs[k])) for k in range(4)]
    for combo in itertools.combinations(range(len(faces)), 4):
        mat = np.array([faces[k][0] for k in combo])
        vec = np.array([faces[k][1] for k in combo])
        if abs(np.linalg.det(mat)) < 1e-10:
            continue
        try:
            x = np.linalg.solve(mat, vec)
        except np.linalg.LinAlgError:
            continue
        add_point(x)
    # dedupe
    unique = []
    for x in candidates:
        if all(np.max(np.abs(x - y)) > 1e-8 for y in unique):
            unique.append(x)
    return unique


def analyze_bag(folder):
    coupon, channels, box_report, inventory_ok = load_bag(folder)
    cells = []
    contradiction = False
    for r in WINDOW_ROWS:
        for c in WINDOW_COLS:
            iv = {}
            measured = {}
            for ch in CHANNELS:
                lo, hi, had = cell_interval(channels, ch, r, c)
                iv[ch] = (lo, hi)
                measured[ch] = had
            d0, d1 = iv["D"]
            s0, s1 = iv["S"]
            b0, b1 = iv["B"]
            i0, i1 = iv["I"]
            u0, u1 = iv["U"]
            vertices = feasible_vertices(d0, d1, s0, s1, b0, b1, i0, i1,
                                         u0, u1, 0.0, 1.0)
            if not vertices:
                contradiction = True
                cells.append({"row": r, "col": c, "measured": measured,
                              "feasible": False, "I_min": None,
                              "S_over_I": None, "A_over_I": None})
                continue
            s_i, a_i, i_min = [], [], []
            for d, s, b, i in vertices:
                u = d + s
                a = i - u - b
                i_min.append(i)
                s_i.append(s / i if i > 0 else np.inf)
                a_i.append(a / i if i > 0 else np.inf)
            cells.append({
                "row": r, "col": c, "measured": measured, "feasible": True,
                "I_min": float(min(i_min)),
                "I_max": float(max(i_min)),
                "S_over_I": [float(min(s_i)), float(max(s_i))],
                "A_over_I": [float(min(a_i)), float(max(a_i))],
            })
    feasible_cells = [x for x in cells if x["feasible"]]
    n = len(cells)
    avg_s_lo = float(np.mean([x["S_over_I"][0] for x in feasible_cells])) if feasible_cells else None
    avg_s_hi = float(np.mean([x["S_over_I"][1] for x in feasible_cells])) if feasible_cells else None
    avg_a_lo = float(np.mean([x["A_over_I"][0] for x in feasible_cells])) if feasible_cells else None
    avg_a_hi = float(np.mean([x["A_over_I"][1] for x in feasible_cells])) if feasible_cells else None
    i_positive = all(x["feasible"] and x["I_min"] > 0.0 for x in cells)

    def verdict(lo, hi, limit):
        if hi <= limit + TOL:
            return "accept"
        if lo > limit + TOL:
            return "reject"
        return "pending"

    v_s = verdict(avg_s_lo, avg_s_hi, SCATTER_LIMIT)
    v_a = verdict(avg_a_lo, avg_a_hi, ABSORBED_LIMIT)
    if contradiction or not i_positive or not inventory_ok or not all(
            b["dark_uniform"] and b["full_uniform"] for b in box_report.values()):
        overall = "reject"
    elif "reject" in (v_s, v_a):
        overall = "reject"
    elif "pending" in (v_s, v_a):
        overall = "pending"
    else:
        overall = "accept"
    return {
        "bag": os.path.basename(folder),
        "branch": coupon["actual_native_transfer_receiver_branch"],
        "held_camera_sha256": coupon["adopted_held_camera_sha256"],
        "benchmark_sha256": coupon["reference_same_fixture_calibration_sha256"],
        "surface_station": coupon["surface_reference_station"],
        "inventory_sha_ok": inventory_ok,
        "calibration_boxes": box_report,
        "guarded_cells": n,
        "all_cells_feasible": not contradiction,
        "positive_I_lower_bound_every_cell": i_positive,
        "window_mean_S_over_I": [avg_s_lo, avg_s_hi],
        "window_mean_A_over_I": [avg_a_lo, avg_a_hi],
        "scatter_verdict": v_s,
        "absorbed_verdict": v_a,
        "overall": overall,
        "cells": cells,
    }


def main():
    folders = sorted(glob.glob(os.path.join(EXTRACT, "J17-*光袋")))
    results = [analyze_bag(f) for f in folders]
    summary = {}
    for branch in ("thin", "deep"):
        rows = [r for r in results if r["branch"] == branch]
        summary[branch] = {
            "bags": [r["bag"] for r in rows],
            "verdicts": {r["bag"].split("-当前")[0]: r["overall"] for r in rows},
            "mean_S_over_I_envelope": [
                min(r["window_mean_S_over_I"][0] for r in rows),
                max(r["window_mean_S_over_I"][1] for r in rows),
            ],
            "mean_A_over_I_envelope": [
                min(r["window_mean_A_over_I"][0] for r in rows),
                max(r["window_mean_A_over_I"][1] for r in rows),
            ],
        }
    out = {"per_bag": results, "branch_summary": summary}
    with open("/workspace/work/out/stage2.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    for r in results:
        print(f"{r['bag'][:22]:22s} {r['branch']:5s} feas={str(r['all_cells_feasible']):5s} "
              f"I+={str(r['positive_I_lower_bound_every_cell']):5s} "
              f"S/I={r['window_mean_S_over_I'][0]:.4f}..{r['window_mean_S_over_I'][1]:.4f} "
              f"A/I={r['window_mean_A_over_I'][0]:.4f}..{r['window_mean_A_over_I'][1]:.4f} "
              f"-> {r['overall']}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
