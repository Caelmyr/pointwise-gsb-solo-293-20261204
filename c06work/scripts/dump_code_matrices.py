#!/usr/bin/env python3
"""Dump full tag-track code matrices for B61-B66 to understand package semantics."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/workspace/c06work/extracted')
PKGS = [f'B6{i}-当次埋层双码原件' for i in range(1, 7)]
TRACK_ROWS = [3, 4, 5, 6, 7, 8]


def load(p):
    return np.array(Image.open(p))


def norm_grid(nat, rec, side, gate):
    img = load(nat).astype(float)
    sup = load(str(nat.with_name(nat.name.replace('native', 'support'))))
    boxes = rec['calibration_blocks_xyxy_inclusive']
    dx0, dy0, dx1, dy1 = boxes['dark']
    bx0, by0, bx1, by1 = boxes['bright']
    d = img[dy0:dy1 + 1, dx0:dx1 + 1].mean()
    b = img[by0:by1 + 1, bx0:bx1 + 1].mean()
    return (img - d) / (b - d), sup == 255, (d, b)


def vec_at(norm, sup, c):
    return [round(float(norm[r, c]), 2) for r in TRACK_ROWS], [bool(sup[r, c]) for r in TRACK_ROWS]


for pkg in PKGS:
    pdir = ROOT / pkg
    rec = json.loads((pdir / 'camera-receipt.json').read_text())
    print(f"\n================ {pkg[:3]} ================")
    for side in ('normal', 'current'):
        for gate in ('A', 'B'):
            nat = pdir / f'{side}-depth-{gate}-native.png'
            norm, sup, (d, b) = norm_grid(nat, rec, side, gate)
            # find columns that have any supported non-floor track cell (|norm|>0.05) or unsupported zeros inside track rows
            interesting = []
            for c in range(72):
                vals, ss = vec_at(norm, sup, c)
                if any(abs(v) > 0.05 for v in vals) or not all(ss):
                    interesting.append((c, vals, ss))
            print(f" {side:7s} gate{gate} (D={d:.0f},B={b:.0f}) columns with track marks/missing:")
            for c, vals, ss in interesting:
                print(f"    col {c:2d}: norm={vals} sup={[int(s) for s in ss]}")
