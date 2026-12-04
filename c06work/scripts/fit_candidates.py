#!/usr/bin/env python3
"""Fit return archive spectra at all five code-candidate A-lines and verify B6x inventory hashes."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '/workspace')
from coherecross.archive import open_spectra
from coherecross.reconstruction import fit_layer_delays
from coherecross.physical import physical_depth_interval

IN = Path('/workspace/data/c06-angle-inputs')
EX = Path('/workspace/c06work/extracted')
CANDS = [11, 12, 24, 25, 26]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ret = open_spectra((IN / 'independent-buried-registration-return.zip').read_bytes())
    main = open_spectra((IN / 'straight-reference-main.zip').read_bytes())
    print('return actual angle:', ret.source.manifest['independently_logged_actual_probe_tilt_degrees'])

    # coverage row support
    cov = np.array(Image.open(IN.parent / 'c06-angle-inputs/independent-buried-registration-return.zip')) if False else None
    cov_img = np.array(Image.open(EX / 'independent-buried-registration-return/spectrometer/detector-independent-coverage.png'))
    print('coverage shape', cov_img.shape, 'unique', np.unique(cov_img)[:5])
    cov_bool = cov_img > 0
    for c in CANDS + [27]:
        print(f'  coverage row {c}: supported spectral bins={int(cov_bool[c].sum())}/{cov_bool.shape[1]}')

    A11 = fit_layer_delays(main, 11, {})['actual_optical_layer_interval_mm']
    print(f'\nmain N1 reference col11 A = {A11:.6f}')
    print('\n=== return fits at candidate columns (angle 18.5, e=.00057, tol [.235,.280]) ===')
    rows = {}
    for c in CANDS:
        r = fit_layer_delays(ret, c, {})
        rows[c] = r
        if r.get('original_optical_reflection_qualified'):
            B = r['actual_optical_layer_interval_mm']
            di = physical_depth_interval(A11, B, 18.5, 0.00057, 0.235, 0.280)
            w = di['physical_observed_depth_interval_mm']
            width = (w[1] - w[0]) if w else None
            print(f'col {c:2d}: first={r["first_optical_delay_layer_mm"]:.6f} second={r["second_optical_delay_layer_mm"]:.6f} '
                  f'B={B:.6f} resid={r["measured_optical_two_reflector_residual_rms"]:.2e} '
                  f'd={di["physical_observed_depth_mm"]:.6f} interval=[{w[0]:.6f},{w[1]:.6f}] width={width:.4f} '
                  f'n={di["measured_group_refractive_index_from_same_ray"]:.4f} -> {di["optical_delay_thickness_decision"]}')
        else:
            print(f'col {c:2d}: NOT QUALIFIED {r.get("condition")} bins={r.get("native_bins_effectively_measured")}')

    # B6x inventory verification
    print('\n=== B6x receipt inventory vs actual member bytes ===')
    for i in range(1, 7):
        pkg = EX / f'B6{i}-当次埋层双码原件'
        rec = json.loads((pkg / 'camera-receipt.json').read_text())
        zpath = IN / f'B6{i}-当次埋层双码原件.zip'
        with zipfile.ZipFile(zpath) as z:
            names = {n.split('/', 1)[1] if '/' in n else n: n for n in z.namelist()}
            ok = True
            for member, want in rec['original_inventory'].items():
                # member path inside zip is like B61-.../normal-depth-A-native.png
                zn = [n for n in z.namelist() if n.endswith(member)][0]
                got = sha(z.read(zn))
                if got != want:
                    ok = False
                    print(f'B6{i} {member} MISMATCH')
            receipt_sha = sha(zpath.read_bytes())
            print(f'B6{i}: all inventory hashes match={ok} zipsha={receipt_sha[:16]} receipt_list_len={len(rec["candidate_actual_Aline_unique_set"])}')

    (Path('/workspace/c06work/out')).mkdir(exist_ok=True)
    out = {'A_main_N1_col11': A11, 'return_angle': 18.5,
           'candidate_fits': {str(c): {k: v for k, v in r.items()} for c, r in rows.items()}}
    (Path('/workspace/c06work/out/candidate_thickness.json')).write_text(
        json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
