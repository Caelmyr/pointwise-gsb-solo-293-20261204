#!/usr/bin/env python3
"""Decode B61-B66 buried-layer dual gate code grids and apply the card's candidate elimination."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/workspace/c06work/extracted')
OUT = Path('/workspace/c06work/out')
PKGS = [f'B6{i}-当次埋层双码原件' for i in range(1, 7)]
CANDS = [11, 12, 24, 25, 26]
TRACK_ROWS = [3, 4, 5, 6, 7, 8]
ERR = 0.006
TOL = 0.045
DIFF_BOUND = 2 * ERR  # each of the two normalized observations carries +/-0.006


def load(p):
    return np.array(Image.open(p))


def block_mean(img, xyxy):
    x0, y0, x1, y1 = xyxy
    return float(img[y0:y1 + 1, x0:x1 + 1].mean())


def decode_gate(pkg_dir, side, gate, receipt):
    """Return normalized 12x72 matrix (NaN where calibration invalid), support bool, calib info."""
    nat = load(pkg_dir / f'{side}-depth-{gate}-native.png').astype(float)
    sup = load(pkg_dir / f'{side}-depth-{gate}-support.png')
    dark_box = receipt['calibration_blocks_xyxy_inclusive']['dark']
    bright_box = receipt['calibration_blocks_xyxy_inclusive']['bright']
    dark_cells_sup = bool((sup[dark_box[1]:dark_box[3] + 1, dark_box[0]:dark_box[2] + 1] == 255).all())
    bright_cells_sup = bool((sup[bright_box[1]:bright_box[3] + 1, bright_box[0]:bright_box[2] + 1] == 255).all())
    d = block_mean(nat, dark_box)
    b = block_mean(nat, bright_box)
    denom = b - d
    norm = (nat - d) / denom if denom > 0 else np.full_like(nat, np.nan)
    return {'norm': norm, 'support': sup == 255, 'dark': d, 'bright': b, 'denom': denom,
            'dark4_all_visible': dark_cells_sup, 'bright4_all_visible': bright_cells_sup}


def candidate_vector(dec, col):
    """Normalized code values at track rows for a candidate column, with support flags."""
    vals = []
    sups = []
    for r in TRACK_ROWS:
        vals.append(float(dec['norm'][r, col]))
        sups.append(bool(dec['support'][r, col]))
    return vals, sups


def main():
    all_evidence = {}
    for pkg in PKGS:
        pdir = ROOT / pkg
        rec = json.loads((pdir / 'camera-receipt.json').read_text())
        name = pkg[:3]
        all_evidence[name] = {'receipt_candidate_list_raw': rec['candidate_actual_Aline_unique_set'],
                              'gates': {}}
        print(f"\n########## {name}  raw candidate list={rec['candidate_actual_Aline_unique_set']}")
        for gate in ('A', 'B'):
            normal = decode_gate(pdir, 'normal', gate, rec)
            current = decode_gate(pdir, 'current', gate, rec)
            all_evidence[name]['gates'][gate] = {
                'normal_calib': {'dark': normal['dark'], 'bright': normal['bright'],
                                 'dark4_visible': normal['dark4_all_visible'], 'bright4_visible': normal['bright4_all_visible']},
                'current_calib': {'dark': current['dark'], 'bright': current['bright'],
                                  'dark4_visible': current['current_dark4_all_visible'] if False else current['dark4_all_visible'],
                                  'bright4_visible': current['bright4_all_visible']},
            }
            print(f"  Gate {gate}: normal D={normal['dark']:.1f} B={normal['bright']:.1f} "
                  f"calibVisible d4={normal['dark4_all_visible']} b4={normal['bright4_all_visible']} | "
                  f"current D={current['dark']:.1f} B={current['bright']:.1f} "
                  f"d4={current['dark4_all_visible']} b4={current['bright4_all_visible']}")
            # original reference code at column 11 (fixed N1 reference)
            o_ref, o_ref_sup = candidate_vector(normal, 11)
            print(f"    ORIGINAL N1 ref col11 gate{gate} norm rows3-8: "
                  f"{[round(v,4) for v in o_ref]} sup={o_ref_sup}")
            for c in CANDS:
                cv, cs = candidate_vector(current, c)
                ov, osup = candidate_vector(normal, c)  # original at same candidate col (usually floor)
                # compare current candidate c vs ORIGINAL REFERENCE col11 (the fixed true N1 code)
                deltas = []
                decisive = []
                missing_slots = []
                for k, r in enumerate(TRACK_ROWS):
                    dual = bool(normal['support'][r, 11] and current['support'][r, c])
                    if not dual:
                        missing_slots.append({'row': r, 'col': c,
                                             'normal_supported': bool(normal['support'][r, 11]),
                                             'current_supported': bool(current['support'][r, c])})
                        continue
                    dv = abs(cv[k] - o_ref[k])
                    deltas.append({'row': r, 'delta': dv, 'c_current': cv[k], 'o_ref11': o_ref[k]})
                    # necessarily out of tolerance after both observation errors
                    if dv - DIFF_BOUND > TOL:
                        decisive.append({'row': r, 'delta': dv, 'excess_after_errors': dv - DIFF_BOUND - TOL})
                maxd = max((d['delta'] for d in deltas), default=None)
                verdict = 'RULED_OUT' if decisive else 'survives'
                print(f"    cand col {c:2d}: curNorm={[round(v,3) for v in cv]} curSup={cs}")
                print(f"               vs O@11: max|d|={None if maxd is None else round(maxd,4)} "
                      f"dualSlots={len(deltas)}/6 missing={len(missing_slots)} decisive={[(d['row'],round(d['delta'],3)) for d in decisive]} -> {verdict}")
                all_evidence[name]['gates'][gate][f'cand_{c}'] = {
                    'current_norm': cv, 'current_support': cs,
                    'original_ref11_norm': o_ref, 'original_ref11_support': o_ref_sup,
                    'deltas_dual': deltas, 'missing_slots': missing_slots,
                    'decisive_mismatches': decisive, 'survives': not decisive,
                    'max_dual_delta': maxd}
        # also: original code at every candidate column (to see whether normal images carry tags elsewhere)
        # dump compact matrices for inspection
        np.savez(OUT / f'code_grids_{name}.npz',
                 **{f'norm_{s}_{g}': decode_gate(pdir, s, g, rec)['norm']
                    for s in ('normal', 'current') for g in ('A', 'B')},
                 **{f'sup_{s}_{g}': decode_gate(pdir, s, g, rec)['support']
                    for s in ('normal', 'current') for g in ('A', 'B')})

    (OUT / 'b6x_code_evidence.json').write_text(json.dumps(all_evidence, indent=1, ensure_ascii=False, default=str))
    print('\nsaved', OUT / 'b6x_code_evidence.json')

    # ---- Combined elimination across ALL six packages and both gates ----
    print('\n================ COMBINED CANDIDATE ATTRIBUTION ================')
    # A candidate is ruled out if ANY package/gate/slot gives a decisive dual-supported mismatch.
    combined = {c: {'decisive': [], 'missing_evidence': [], 'dual_comparisons': 0, 'max_delta': 0.0} for c in CANDS}
    for name, ev in all_evidence.items():
        for gate in ('A', 'B'):
            g = ev['gates'][gate]
            for c in CANDS:
                ce = g[f'cand_{c}']
                combined[c]['dual_comparisons'] += len(ce['deltas_dual'])
                for d in ce['deltas_dual']:
                    combined[c]['max_delta'] = max(combined[c]['max_delta'], d['delta'])
                for dm in ce['decisive_mismatches']:
                    combined[c]['decisive'].append({'package': name, 'gate': gate, **dm})
                for m in ce['missing_slots']:
                    combined[c]['missing_evidence'].append({'package': name, 'gate': gate, **m})
    survivors = []
    for c in CANDS:
        info = combined[c]
        ruled = bool(info['decisive'])
        print(f"candidate A-line {c:2d}: {'RULED OUT' if ruled else 'COMPATIBLE (survives)'} "
              f"dualComparisons={info['dual_comparisons']} maxDelta={info['max_delta']:.4f} "
              f"decisiveCount={len(info['decisive'])} missingCellCount={len(info['missing_evidence'])}")
        for dm in info['decisive'][:6]:
            print(f"    decisive: {dm['package']} gate{dm['gate']} row{dm['row']} delta={dm['delta']:.4f} "
                  f"excess={dm['excess_after_errors']:.4f}")
        if not ruled:
            survivors.append(c)
    print('SURVIVING CANDIDATES:', survivors)
    (OUT / 'b6x_combined_attribution.json').write_text(json.dumps(
        {'error_budget_per_observation': ERR, 'tolerance': TOL, 'difference_bound_used': DIFF_BOUND,
         'candidates': combined, 'survivors': survivors}, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
