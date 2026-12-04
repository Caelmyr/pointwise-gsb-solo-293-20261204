#!/usr/bin/env python3
"""Decode C06 angle-planning evidence grids: blocker masks, original pupil, clock gate."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/workspace/c06work/extracted')
ANGLES = json.load(open(ROOT / 'straight-reference-main/coherence-original.json'))[
    'optical_surface_aperture_angles_deg_at_original_rows']
SITES = {'N1': 11, 'N2': 27, 'S1': 46, 'S2': 61}
STEP = 0.25
DRIFT = 0.18
FLOOR = 0.63


def load_gray(p):
    return np.array(Image.open(p))


def cell_report(mask, passimg, supimg, pupil, col, name):
    """Per angle row: blocker pass/support booleans and pupil linear brightness."""
    rows = []
    for i, ang in enumerate(ANGLES):
        bp = bool(passimg[i, col] == 255)
        bs = bool(supimg[i, col] == 255)
        lin = pupil[i, col] / 65535.0
        rows.append((i, ang, bp, bs, lin))
    return rows


def main():
    bp_img = load_gray(ROOT / '同次接收臂挡片原件/current-pupil-pass.png')
    bs_img = load_gray(ROOT / '同次接收臂挡片原件/current-pupil-support.png')
    pup = load_gray(ROOT / 'straight-reference-main/calibration/physical-receiver-aperture-photo.png')
    print('shapes', bp_img.shape, bs_img.shape, pup.shape, 'nangles', len(ANGLES),
          'angle range', ANGLES[0], ANGLES[-1])

    # overall mask coverage counts
    print('blocker pass true cells:', int((bp_img == 255).sum()), '/', bp_img.size)
    print('blocker support true cells:', int((bs_img == 255).sum()), '/', bs_img.size)
    print('pass&support true:', int(((bp_img == 255) & (bs_img == 255)).sum()))

    # For each station column: list angle rows where each condition holds
    for name, col in SITES.items():
        print(f'\n===== station {name} col={col} =====')
        rep = cell_report(None, bp_img, bs_img, pup, col, name)
        cond_both = [(i, a, lin) for i, a, bp, bs, lin in rep if bp and bs]
        cond_pup = [(i, a, lin) for i, a, bp, bs, lin in rep if lin >= FLOOR]
        cond_all = [(i, a, lin) for i, a, bp, bs, lin in rep if bp and bs and lin >= FLOOR]
        print(' blocker pass&support angle rows:', [(a, round(lin, 3)) for i, a, lin in cond_both])
        print(' pupil>=.63 angle rows:', [a for i, a, lin in cond_pup])
        print(' ALL three (blocker both + pupil>=.63):', [(a, round(lin, 4)) for i, a, lin in cond_all])

    # ASCII map: rows = angle index (downsample? print all 273 is too many; print range compact)
    # Build a compact map for station columns around candidate bands: print every row with marks for 4 cols
    print('\nRow map (angle | N1 N2 S1 S2): B=blockerP&S ok, p=pupil>=.63, *=both')
    for i, a in enumerate(ANGLES):
        marks = []
        for name, col in SITES.items():
            bok = bp_img[i, col] == 255 and bs_img[i, col] == 255
            pok = pup[i, col] / 65535.0 >= FLOOR
            marks.append('*' if (bok and pok) else ('B' if bok else ('p' if pok else '.')))
        if any(m != '.' for m in marks) or (i % 8 == 0):
            print(f'{i:3d} {a:6.2f}  {marks[0]} {marks[1]} {marks[2]} {marks[3]}')

    # Clock gate image decode
    gate = load_gray(ROOT / 'straight-reference-main/calibration/independent-physical-camera-stage-gate.png')
    card = json.load(open(ROOT / 'straight-reference-main/calibration/recorded-angle-actuator-contact-state.json'))
    print('\n===== clock gate =====')
    print('gate shape', gate.shape, 'unique', np.unique(gate))
    g = gate.astype(float) / 65535.0
    print('normalized unique levels:', sorted(set(np.round(np.unique(g), 4))))
    pc = card['physical_coordinates_in_gate_original']
    first = pc['independent_clock_start_column']
    scale = pc['milliseconds_per_native_gate_pixel']
    for nm in ('real_stable_contact_sensor_rows', 'measured_minimum_actuator_settling_sensor_rows'):
        y0, y1 = pc[nm]
        prof = g[y0:y1 + 1, first:].mean(axis=0)
        sig = prof >= 0.55
        spans = np.flatnonzero(sig)
        runs = np.split(spans, np.flatnonzero(np.diff(spans) > 1) + 1) if len(spans) else []
        lengths = [len(r) for r in runs]
        print(f'{nm}: rows {y0}-{y1}, start col {first}, profile>=.55 cols(rel)={spans.tolist()}')
        print('  run lengths (pixels=ms):', lengths, 'max ms=', max(lengths) * scale if lengths else 0)
        print('  profile=', np.round(prof, 3).tolist())


if __name__ == '__main__':
    main()
