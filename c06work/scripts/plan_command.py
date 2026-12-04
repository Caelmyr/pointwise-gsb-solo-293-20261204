#!/usr/bin/env python3
"""C06 Part 1: enumerate the single tilted-arm command under all card constraints."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '/workspace')
from coherecross.archive import open_spectra
from coherecross.reconstruction import fit_layer_delays
from coherecross.physical import physical_depth_interval

EX = Path('/workspace/c06work/extracted')
IN = Path('/workspace/data/c06-angle-inputs')
OUT = Path('/workspace/c06work/out')

STEP = 0.25
DRIFT = 0.18
ANGLE_RECORD_ERR = 0.04
FLOOR = 0.63
E = 0.00057
W_MAX = 0.034
N_LO, N_HI = 1.38, 1.72
TIMING_MS = 9.5

SITES = {'N1': 11, 'N2': 27, 'S1': 46, 'S2': 61}
PAIRS = {'north_assembly': ['N1', 'N2'], 'south_sorting': ['S1', 'S2']}


def main():
    main_zip = (IN / 'straight-reference-main.zip').read_bytes()
    case = open_spectra(main_zip)
    manifest = case.source.manifest
    angles = np.asarray(manifest['optical_surface_aperture_angles_deg_at_original_rows'], dtype=float)
    assert len(angles) == 273 and np.allclose(np.diff(angles), STEP)

    pupil = np.array(Image.open(EX / 'straight-reference-main/calibration/physical-receiver-aperture-photo.png')).astype(float) / 65535.0
    bpass = np.array(Image.open(EX / '同次接收臂挡片原件/current-pupil-pass.png')) == 255
    bsup = np.array(Image.open(EX / '同次接收臂挡片原件/current-pupil-support.png')) == 255

    # clock gate via workbench operation
    from coherecross.physical import native_hardware_capture_gate
    gate = native_hardware_capture_gate(case, {})
    stable_ms = gate['original_detector_stable_state_ms']
    settle_ms = gate['independently_measured_optical_arm_settling_ms']
    print(f'clock: stable_contact={stable_ms} ms, settling={settle_ms} ms, exposure+trigger={TIMING_MS} ms '
          f'-> timing_ok={TIMING_MS <= stable_ms}')

    # A readings from native wavenumber raw path (workbench two-interface fit)
    A = {}
    for name, col in SITES.items():
        r = fit_layer_delays(case, col, {})
        A[name] = r['actual_optical_layer_interval_mm']
        print(f'A {name} col{col} = {A[name]:.6f} mm (qualified={r["original_optical_reflection_qualified"]})')

    idx_of_angle = {round(a, 4): i for i, a in enumerate(angles)}

    def row_usable(i, col):
        """All three independent evidence conditions at one registered row/line."""
        return bool(bpass[i, col] and bsup[i, col] and pupil[i, col] >= FLOOR)

    def command_robust(c, stations):
        """Full drift interval [c-.18,c+.18] promised by adjacent endpoint rows c-.25,c,c+.25."""
        need_angles = [round(c - STEP, 4), round(c, 4), round(c + STEP, 4)]
        rows = []
        for a in need_angles:
            if a not in idx_of_angle:
                return None
            rows.append(idx_of_angle[a])
        per_station = {}
        ok = True
        min_pupil = 1.0
        for st in stations:
            col = SITES[st]
            cells = []
            for i in rows:
                cells.append({'angle': float(angles[i]), 'row': int(i), 'col': col,
                              'blocker_pass': bool(bpass[i, col]), 'blocker_support': bool(bsup[i, col]),
                              'pupil_linear': float(pupil[i, col]),
                              'usable': row_usable(i, col)})
                min_pupil = min(min_pupil, pupil[i, col])
            station_ok = all(cell['usable'] for cell in cells)
            per_station[st] = cells
            ok &= station_ok
        return {'command_deg': c, 'required_rows': need_angles, 'stations': per_station,
                'robust': bool(ok), 'min_pupil_over_required_cells': float(min_pupil)}

    def predicted_width_worst(Aval, c):
        """Worst post-shot thickness interval width over beta envelope and n range.

        Future B is compatible with B = A*sqrt(1-(sin beta/n)^2); the workbench
        interval propagator adds independent +/-E on both A and B. We evaluate the
        exact interval endpoints at the envelope angle extremes and n extremes and
        return the maximum width. Also fold the post-shot recorded-angle +/-0.04.
        """
        cabs = abs(c)
        beta_lo = max(0.0, cabs - DRIFT - ANGLE_RECORD_ERR)
        beta_hi = cabs + DRIFT + ANGLE_RECORD_ERR
        worst = 0.0
        worst_detail = None
        for beta in (beta_lo, cabs, beta_hi):
            s = math.sin(math.radians(beta))
            for n in (N_LO, N_HI):
                Bpred = Aval * math.sqrt(max(0.0, 1.0 - (s / n) ** 2))
                di = physical_depth_interval(Aval, Bpred, beta if beta > 0 else 0.001, E, 0.235, 0.280)
                iv = di['physical_observed_depth_interval_mm']
                if iv is None:
                    continue
                w = iv[1] - iv[0]
                if w > worst:
                    worst = w
                    worst_detail = {'beta': beta, 'n': n, 'B_pred': Bpred, 'interval': iv, 'width': w,
                                     'ideal_d': di['physical_observed_depth_mm']}
        return worst, worst_detail

    report = {'constraints': {'step_deg': STEP, 'drift_deg': DRIFT, 'recorded_angle_error_deg': ANGLE_RECORD_ERR,
                             'min_pupil_linear': FLOOR, 'optical_error_mm': E, 'max_interval_width_mm': W_MAX,
                             'n_range': [N_LO, N_HI], 'timing_budget_ms': TIMING_MS,
                             'stable_contact_ms': stable_ms, 'settling_ms': settle_ms},
              'A_readings_mm': A, 'pairs': {}}

    print('\n=== command enumeration per pair ===')
    recommendations = {}
    for pair_name, stations in PAIRS.items():
        candidates = []
        for k in range(-136, 137):  # -34..34 on .25
            c = round(k * STEP, 4)
            rob = command_robust(c, stations)
            if rob is None:
                continue
            widths = {}
            width_ok = True
            for st in stations:
                wmax, detail = predicted_width_worst(A[st], c)
                widths[st] = {'Wmax_mm': wmax, 'detail': detail, 'resolution_ok': wmax <= W_MAX}
                width_ok &= wmax <= W_MAX
            rec = {**rob, 'resolution': widths, 'resolution_ok': bool(width_ok),
                   'all_constraints_ok': bool(rob['robust'] and width_ok)}
            candidates.append(rec)
        feasible = [r for r in candidates if r['all_constraints_ok']]
        print(f'\n-- {pair_name} {stations}: robust+resolution feasible commands: '
              f"{[r['command_deg'] for r in feasible]}")
        for r in feasible:
            wstr = ' '.join(f"{st}:Wmax={r['resolution'][st]['Wmax_mm']:.4f}" for st in stations)
            print(f"   c={r['command_deg']:+6.2f} minPupil={r['min_pupil_over_required_cells']:.4f} {wstr}")
        # tie-break: maximize minimum pupil margin, then maximize minimum resolution margin
        def score(r):
            res_margin = min(W_MAX - r['resolution'][st]['Wmax_mm'] for st in stations)
            pup_margin = r['min_pupil_over_required_cells'] - FLOOR
            return (pup_margin + res_margin * 10, r['min_pupil_over_required_cells'])
        if feasible:
            best = max(feasible, key=score)
            recommendations[pair_name] = best['command_deg']
            print(f"   RECOMMENDED for {pair_name}: {best['command_deg']:+.2f} "
                  f"(score pupMargin={best['min_pupil_over_required_cells']-FLOOR:.4f}, "
                  f"Wmax={ {st: round(best['resolution'][st]['Wmax_mm'],5) for st in stations} })")
        report['pairs'][pair_name] = {'stations': stations, 'all_commands': candidates,
                                      'feasible_commands': [r['command_deg'] for r in feasible],
                                      'recommended_command_deg': recommendations.get(pair_name)}

    (OUT / 'part1_command_planning.json').write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print('\nsaved', OUT / 'part1_command_planning.json')


if __name__ == '__main__':
    main()
