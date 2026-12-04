#!/usr/bin/env python3
"""Read C06 native spectra with the CoherenceCross workbench and compute A/B paths."""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/workspace')

from coherecross.archive import open_spectra
from coherecross.reconstruction import fit_layer_delays
from coherecross.physical import ordinary_angle_dependent_layer_depth

IN = Path('/workspace/data/c06-angle-inputs')
OUT = Path('/workspace/c06work/out')

FILES = {
    'main': 'straight-reference-main.zip',
    'north-arm': 'current-physical-arm-north.zip',
    'south-arm': 'current-physical-arm-south.zip',
    'return': 'independent-buried-registration-return.zip',
    'pos20': 'measured-positive-angle.zip',
    'neg20': 'measured-negative-angle.zip',
    'low4': 'measured-turn-reference-low-angle.zip',
}
COLS = {'N1': 11, 'N2': 27, 'S1': 46, 'S2': 61}


def main():
    cases = {}
    for key, fn in FILES.items():
        raw = (IN / fn).read_bytes()
        cases[key] = open_spectra(raw)
        m = cases[key].source.manifest
        print(f"== {key}: {fn} sha={cases[key].source.archive_sha[:16]} "
              f"req={m.get('requested_camera_tilt_degrees')} actual={m.get('independently_logged_actual_probe_tilt_degrees')} "
              f"shape={cases[key].shape} coverage_frac={float(cases[key].valid.mean()):.4f}")

    print('\n=== fit_layer_delays at the four registered stations (default workbench controls) ===')
    paths = {}
    for key, case in cases.items():
        paths[key] = {}
        for name, col in COLS.items():
            r = fit_layer_delays(case, col, {})
            paths[key][name] = r
            if r.get('original_optical_reflection_qualified'):
                print(f"{key:10s} {name} col={col:2d} first={r['first_optical_delay_layer_mm']:.6f} "
                      f"second={r['second_optical_delay_layer_mm']:.6f} A/Bgap={r['actual_optical_layer_interval_mm']:.6f} "
                      f"resid={r['measured_optical_two_reflector_residual_rms']:.2e} cov={r['measured_detector_coverage_fraction']:.3f}")
            else:
                print(f"{key:10s} {name} col={col:2d} NOT QUALIFIED {r.get('condition')} "
                      f"bins={r.get('native_bins_effectively_measured')} cov={r.get('measured_detector_coverage_fraction')}")

    result = {'paths': {k: {n: {kk: (vv if not hasattr(vv, 'tolist') else vv.tolist())
                                for kk, vv in r.items()} for n, r in d.items()} for k, d in paths.items()}}
    (OUT / 'optical_paths.json').write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))

    print('\n=== material-angle pairings (tolerance [0.235,0.280], error default .00057) ===')
    pairings = [
        ('main+pos20 ALL default sites', 'pos20', {}),
        ('main+neg20 ALL default sites', 'neg20', {}),
        ('main+low4 ALL default sites', 'low4', {}),
        ('main+return ALL default sites', 'return', {}),
        ('main+north N1,N2 same cols', 'north-arm',
         {'original_ordinary_registered_surface_line_pairs': {'N1': [11, 11], 'N2': [27, 27]}}),
        ('main+south S1,S2 same cols', 'south-arm',
         {'original_ordinary_registered_surface_line_pairs': {'S1': [46, 46], 'S2': [61, 61]}}),
        ('main+north ALL four same cols', 'north-arm',
         {'original_ordinary_registered_surface_line_pairs': {n: [c, c] for n, c in COLS.items()}}),
        ('main+south ALL four same cols', 'south-arm',
         {'original_ordinary_registered_surface_line_pairs': {n: [c, c] for n, c in COLS.items()}}),
        ('main+return N1:[11,11],N2:[27,27]', 'return',
         {'original_ordinary_registered_surface_line_pairs': {'N1': [11, 11], 'N2': [27, 27]}}),
    ]
    ang_results = {}
    for label, second_key, extra in pairings:
        settings = {'minimum_accepted_material_height_mm': 0.235,
                   'maximum_accepted_material_height_mm': 0.280, **extra}
        try:
            obs = ordinary_angle_dependent_layer_depth(cases['main'], cases[second_key], settings)
            ang_results[label] = obs
            print(f'\n-- {label} (second actual angle {cases[second_key].source.manifest["independently_logged_actual_probe_tilt_degrees"]})')
            for row in obs['ordinary_reported_matched_angle_material_depths']:
                iv = row.get('physical_observed_depth_interval_mm')
                print(f"   {row['observed_registered_front_surface_layer_site']:3s} A={row['original_normal_optical_layer_gap_mm']:.6f} "
                      f"B={row['independent_tilted_optical_delay_mm']:.6f} beta={row.get('recorded_witness_angle_degrees')} "
                      f"d={row.get('physical_observed_depth_mm')} interval={iv} n={row.get('measured_group_refractive_index_from_same_ray')} "
                      f"-> {row['optical_delay_thickness_decision']}")
        except Exception as e:
            print(f'\n-- {label} FAILED: {type(e).__name__}: {e}')
            ang_results[label] = {'error': f'{type(e).__name__}: {e}'}

    (OUT / 'material_angle_recomputations.json').write_text(
        json.dumps(ang_results, indent=1, ensure_ascii=False, default=str))
    print('\nsaved', OUT / 'optical_paths.json', OUT / 'material_angle_recomputations.json')


if __name__ == '__main__':
    main()
