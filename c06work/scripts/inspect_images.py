#!/usr/bin/env python3
"""Inspect C06 original PNG grids: sizes, modes, unique values, ascii render."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/workspace/c06work/extracted')
INPUTS = Path('/workspace/data/c06-angle-inputs')


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def show_img(p: Path, max_w=80):
    im = Image.open(p)
    a = np.array(im)
    print(f"\n--- {p.relative_to(ROOT)}")
    print(f"  mode={im.mode} size={im.size} shape={a.shape} dtype={a.dtype} "
          f"min={a.min()} max={a.max()} unique={np.unique(a)[:20]} (n={len(np.unique(a))})")
    if a.ndim == 2 and a.shape[0] <= 40 and a.shape[1] <= 120:
        # ascii render of grayscale-ish
        chars = ' .:-=+*#%@'
        for row in a:
            if a.max() > 0:
                idx = np.clip((row.astype(float) / max(a.max(), 1)) * (len(chars) - 1), 0, len(chars) - 1).astype(int)
            else:
                idx = np.zeros_like(row, dtype=int)
            print('   |' + ''.join(chars[i] for i in idx) + '|')
    return a


def main():
    # verify zip hashes referenced by receipts
    checks = {
        'straight-reference-main.zip': '88a1e8187b57c49d2fb1f962070507c90018bf5ac8864a95390c62a1cb2774b1',
        'independent-buried-registration-return.zip': '564da8d0edf0280092a4a54a046dd032800ff4b6c17a01f85763d220550a1f4e',
    }
    for name, want in checks.items():
        got = sha256(INPUTS / name)
        print(f"ZIP sha {name}: {got} match={got == want}")

    # all PNGs under extracted: summary first
    pngs = sorted(ROOT.rglob('*.png'))
    print(f"\n=== {len(pngs)} PNGs total ===")
    for p in pngs:
        im = Image.open(p)
        a = np.array(im)
        uniq = np.unique(a)
        print(f"{p.relative_to(ROOT)!s:70s} mode={im.mode} size={im.size} "
              f"min={a.min()} max={a.max()} nunique={len(uniq)}")

    # detailed render of the small mask/tag images
    for rel in [
        '同次接收臂挡片原件/current-pupil-pass.png',
        '同次接收臂挡片原件/current-pupil-support.png',
        'B61-当次埋层双码原件/normal-depth-A-native.png',
        'B61-当次埋层双码原件/normal-depth-A-support.png',
        'B61-当次埋层双码原件/normal-depth-B-native.png',
        'B61-当次埋层双码原件/current-depth-A-native.png',
        'B61-当次埋层双码原件/current-depth-A-support.png',
        'B61-当次埋层双码原件/current-depth-B-native.png',
        'B61-当次埋层双码原件/current-depth-B-support.png',
    ]:
        show_img(ROOT / rel)


if __name__ == '__main__':
    main()
