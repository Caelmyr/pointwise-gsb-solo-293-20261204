#!/usr/bin/env python3
"""C06 authoritative handoff builder.

Recomputes every C06 decision from the original ZIPs using the CoherenceCross
engine for the spectral two-interface fits and the normal/tilted thickness
convention, plus direct decoding of the new blocker mask and B61-B66 dual-gate
code grids. Writes the reopenable handoff bundle to /workspace/C06-handoff.
"""
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, '/workspace')
from coherecross.archive import open_spectra
from coherecross.physical import native_hardware_capture_gate, physical_depth_interval
from coherecross.reconstruction import fit_layer_delays

INPUTS = Path('/workspace/data/c06-angle-inputs')
EXTRACT = Path('/workspace/c06work/extracted')
HANDOFF = Path('/workspace/C06-handoff')
TABLES = HANDOFF / 'tables'
FIGS = HANDOFF / 'figures'
for d in (HANDOFF, TABLES, FIGS):
    d.mkdir(parents=True, exist_ok=True)

STEP = 0.25
DRIFT = 0.18
ANGLE_RECORD_ERR = 0.04
FLOOR = 0.63
E = 0.00057
W_LIMIT = 0.034
TOL_LO, TOL_HI = 0.235, 0.280
N_LO, N_HI = 1.38, 1.72
EXPOSURE_MS = 9.5
CANDS = [11, 12, 24, 25, 26]
TRACK_ROWS = [3, 4, 5, 6, 7, 8]
CODE_ERR = 0.006
CODE_TOL = 0.045
DIFF_BOUND = 2 * CODE_ERR
STATIONS = {'N1': 11, 'N2': 27, 'S1': 46, 'S2': 61}
PAIRS = {'north_assembly': ['N1', 'N2'], 'south_sorting': ['S1', 'S2']}
CAMERA_FILES = {
    'main_zero': 'straight-reference-main.zip',
    'arm_north_trial_21p75': 'current-physical-arm-north.zip',
    'arm_south_trial_22n25': 'current-physical-arm-south.zip',
    'return_old_sample_18p5': 'independent-buried-registration-return.zip',
    'measured_positive_20': 'measured-positive-angle.zip',
    'measured_negative_20': 'measured-negative-angle.zip',
    'measured_turn_low_4': 'measured-turn-reference-low-angle.zip',
}
CUSTOM_FILES = {
    'blocker_C06-UO-retainer-5': '同次接收臂挡片原件.zip',
    **{f'B6{i}_buried_dual_code': f'B6{i}-当次埋层双码原件.zip' for i in range(1, 7)},
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=np_default))


def load_png(p):
    return np.array(Image.open(p))


# ---------------------------------------------------------------- evidence SHAs
sha_in = {name: sha256_file(INPUTS / fn) for name, fn in {**CAMERA_FILES, **CUSTOM_FILES}.items()}
main_sha = sha_in['main_zero']
return_sha = sha_in['return_old_sample_18p5']
blocker_receipt = json.loads((EXTRACT / '同次接收臂挡片原件/camera-receipt.json').read_text())
b_receipts = {f'B6{i}': json.loads((EXTRACT / f'B6{i}-当次埋层双码原件/camera-receipt.json').read_text())
              for i in range(1, 7)}

integrity = {
    'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'input_dir': str(INPUTS),
    'zip_sha256': sha_in,
    'blocker_receipt_binds_main_sha': blocker_receipt['same_native_straight_archive_sha256'],
    'blocker_binding_matches_main': blocker_receipt['same_native_straight_archive_sha256'] == main_sha,
    'b6x_bindings': {},
    'b6x_member_inventory_verified': {},
}
for name, rec in b_receipts.items():
    integrity['b6x_bindings'][name] = {
        'binds_main': rec['same_native_straight_archive_sha256'],
        'binds_return': rec['native_current_return_archive_sha256'],
        'main_match': rec['same_native_straight_archive_sha256'] == main_sha,
        'return_match': rec['native_current_return_archive_sha256'] == return_sha,
        'candidate_set': rec['candidate_actual_Aline_unique_set'],
        'actual_working_angle_deg': rec['actual_working_angle_deg'],
    }
    pdir = EXTRACT / f'{name}-当次埋层双码原件'
    ok = True
    for member, want in rec['original_inventory'].items():
        got = sha256_file(pdir / member)
        ok &= (got == want)
    integrity['b6x_member_inventory_verified'][name] = ok
integrity['blocker_member_inventory_verified'] = all(
    sha256_file(EXTRACT / '同次接收臂挡片原件' / m) == w
    for m, w in blocker_receipt['original_inventory'].items())

# ---------------------------------------------------------------- camera cases
cases = {key: open_spectra((INPUTS / fn).read_bytes()) for key, fn in CAMERA_FILES.items()}
main_case = cases['main_zero']
angles = np.asarray(main_case.source.manifest['optical_surface_aperture_angles_deg_at_original_rows'], float)
assert len(angles) == 273 and np.allclose(np.diff(angles), STEP)
angle_row = {round(float(a), 4): i for i, a in enumerate(angles)}

A_read = {}
for st, col in STATIONS.items():
    fit = fit_layer_delays(main_case, col, {})
    A_read[st] = {'A_mm': fit['actual_optical_layer_interval_mm'],
                  'first_delay_mm': fit['first_optical_delay_layer_mm'],
                  'second_delay_mm': fit['second_optical_delay_layer_mm'],
                  'residual_rms': fit['measured_optical_two_reflector_residual_rms'],
                  'qualified': bool(fit['original_optical_reflection_qualified']),
                  'Aline_col': col}

gate = native_hardware_capture_gate(main_case, {})
clock = {'stable_contact_ms': gate['original_detector_stable_state_ms'],
         'actuator_settling_ms': gate['independently_measured_optical_arm_settling_ms'],
         'exposure_plus_trigger_ms': EXPOSURE_MS,
         'fits_stable_window': bool(EXPOSURE_MS <= gate['original_detector_stable_state_ms']),
         'clock_start_column': 9, 'ms_per_gate_pixel': 1.0,
         'stable_rows': [6, 9], 'settling_rows': [12, 14]}

# ---------------------------------------------------------------- blocker / pupil grids
pupil = load_png(EXTRACT / 'straight-reference-main/calibration/physical-receiver-aperture-photo.png').astype(float) / 65535.0
bpass = load_png(EXTRACT / '同次接收臂挡片原件/current-pupil-pass.png') == 255
bsup = load_png(EXTRACT / '同次接收臂挡片原件/current-pupil-support.png') == 255

missing_blocker_cells = []
for y, x in zip(*np.where(~bsup)):
    missing_blocker_cells.append({'grid': 'current-pupil-support.png', 'angle_row': int(y),
                                  'angle_deg': round(float(angles[y]), 2), 'Aline_col': int(x),
                                  'pass_value_at_cell': int(load_png(EXTRACT / '同次接收臂挡片原件/current-pupil-pass.png')[y, x])})


def cell_evidence(c, st):
    col = STATIONS[st]
    i = angle_row[round(c, 4)]
    return {'angle_deg': c, 'angle_row': i, 'Aline_col': col,
            'blocker_pass': bool(bpass[i, col]), 'blocker_support': bool(bsup[i, col]),
            'pupil_linear_brightness': round(float(pupil[i, col]), 6),
            'pupil_ge_0_63': bool(pupil[i, col] >= FLOOR),
            'usable': bool(bpass[i, col] and bsup[i, col] and pupil[i, col] >= FLOOR)}


def command_check(c, stations):
    need = [round(c - STEP, 4), round(c, 4), round(c + STEP, 4)]
    if any(a not in angle_row for a in need):
        return None
    out = {'command_deg': c, 'grid_step_deg': STEP, 'drift_half_width_deg': DRIFT,
           'promised_segments': [[need[0], need[1]], [need[1], need[2]]],
           'endpoint_rows_checked': [angle_row[a] for a in need], 'stations': {}}
    ok = True
    min_pup = 1.0
    for st in stations:
        cells = [cell_evidence(a, st) for a in need]
        out['stations'][st] = cells
        station_ok = all(x['usable'] for x in cells)
        ok &= station_ok
        min_pup = min(min_pup, *(x['pupil_linear_brightness'] for x in cells))
    out['robust_all_stations_present_over_full_drift'] = bool(ok)
    out['min_pupil_linear_over_required_cells'] = round(min_pup, 6)
    return out


def worst_interval_width(Aval, c):
    """Worst workbench thickness-interval width over angle envelope and n range."""
    cab = abs(c)
    betas = [max(0.0, cab - DRIFT - ANGLE_RECORD_ERR), cab, cab + DRIFT + ANGLE_RECORD_ERR]
    worst_w, worst = 0.0, None
    for beta in betas:
        for n in (N_LO, N_HI):
            s = math.sin(math.radians(max(beta, 0.001)))
            Bpred = Aval * math.sqrt(max(0.0, 1.0 - (s / n) ** 2))
            di = physical_depth_interval(Aval, Bpred, max(beta, 0.001), E, TOL_LO, TOL_HI)
            iv = di.get('physical_observed_depth_interval_mm')
            if iv is None:
                return None, {'reason': 'degenerate interval at envelope', 'beta': beta, 'n': n}
            w = iv[1] - iv[0]
            if w > worst_w:
                worst_w, worst = w, {'beta_deg': round(beta, 4), 'n': n, 'B_pred_mm': round(Bpred, 6),
                                     'interval_mm': [round(iv[0], 6), round(iv[1], 6)], 'width_mm': round(w, 6)}
    return round(worst_w, 6), worst


# enumerate command grid for both pairs
command_rows = []
pair_planning = {}
for pair_name, stations in PAIRS.items():
    cmds = []
    for k in range(-136, 137):
        c = round(k * STEP, 4)
        chk = command_check(c, stations)
        if chk is None:
            continue
        widths, res_ok = {}, True
        for st in stations:
            wmax, detail = worst_interval_width(A_read[st]['A_mm'], c)
            widths[st] = {'Wmax_mm': wmax, 'worst_case': detail, 'resolution_ok': bool(wmax is not None and wmax <= W_LIMIT)}
            res_ok &= widths[st]['resolution_ok']
        feasible = bool(chk['robust_all_stations_present_over_full_drift'] and res_ok and abs(c) >= 1.0)
        rec = {'command': chk, 'resolution': widths, 'resolution_ok': res_ok, 'feasible_tilt_command': feasible}
        cmds.append(rec)
        command_rows.append({
            'workstation_pair': pair_name, 'command_deg': f'{c:+.2f}',
            'robust_three_rows': chk['robust_all_stations_present_over_full_drift'],
            'min_pupil_linear': chk['min_pupil_linear_over_required_cells'],
            **{f'Wmax_{st}_mm': widths[st]['Wmax_mm'] for st in stations},
            'width_limit_0p034_ok': res_ok, 'feasible': feasible})
    feasible_cmds = [r['command']['command_deg'] for r in cmds if r['feasible_tilt_command']]
    pair_planning[pair_name] = {'stations': stations, 'feasible_commands': feasible_cmds, 'enumeration': cmds}

# adopted command: north pair at the exact retained north-arm trial angle +21.75
ADOPTED_PAIR = 'north_assembly'
ADOPTED_CMD = 21.75
ALTERNATE_PAIR = 'south_sorting'
ALTERNATE_CMD = -22.25
adopted_check = command_check(ADOPTED_CMD, PAIRS[ADOPTED_PAIR])
alternate_check = command_check(ALTERNATE_CMD, PAIRS[ALTERNATE_PAIR])
adopted_widths = {st: worst_interval_width(A_read[st]['A_mm'], ADOPTED_CMD)[0] for st in PAIRS[ADOPTED_PAIR]}
alternate_widths = {st: worst_interval_width(A_read[st]['A_mm'], ALTERNATE_CMD)[0] for st in PAIRS[ALTERNATE_PAIR]}

# ---------------------------------------------------------------- trial recomputations
def mate(first_key, second_key, pairs):
    from coherecross.physical import ordinary_angle_dependent_layer_depth
    settings = {'minimum_accepted_material_height_mm': TOL_LO, 'maximum_accepted_material_height_mm': TOL_HI,
                'original_ordinary_registered_surface_line_pairs': {n: [STATIONS[n], STATIONS[n]] for n in pairs}}
    obs = ordinary_angle_dependent_layer_depth(cases[first_key], cases[second_key], settings)
    rows = []
    for r in obs['ordinary_reported_matched_angle_material_depths']:
        iv = r.get('physical_observed_depth_interval_mm')
        rows.append({'site': r['observed_registered_front_surface_layer_site'],
                     'Aline_primary': r['first_optical_original_Aline'],
                     'Aline_secondary': r['declared_second_ordinary_front_surface_Aline'],
                     'A_normal_optical_gap_mm': r['original_normal_optical_layer_gap_mm'],
                     'B_tilted_optical_delay_mm': r['independent_tilted_optical_delay_mm'],
                     'actual_angle_deg': r.get('recorded_witness_angle_degrees'),
                     'ideal_depth_mm': r.get('physical_observed_depth_mm'),
                     'depth_interval_mm': iv,
                     'interval_width_mm': (round(iv[1] - iv[0], 6) if iv else None),
                     'inferred_n': r.get('measured_group_refractive_index_from_same_ray'),
                     'decision': r['optical_delay_thickness_decision']})
    return {'secondary_archive_sha256': cases[second_key].source.archive_sha,
            'secondary_case': CAMERA_FILES[second_key], 'rows': rows}

trial_recompute = {
    'north_arm_plus21p75_N': mate('main_zero', 'arm_north_trial_21p75', ['N1', 'N2']),
    'south_arm_minus22p25_S': mate('main_zero', 'arm_south_trial_22n25', ['S1', 'S2']),
    'positive_20_N': mate('main_zero', 'measured_positive_20', ['N1', 'N2']),
    'negative_20_S': mate('main_zero', 'measured_negative_20', ['S1', 'S2']),
    'low_turn_plus4_all': mate('main_zero', 'measured_turn_low_4', list(STATIONS)),
    'return_18p5_N_default_columns': mate('main_zero', 'return_old_sample_18p5', ['N1', 'N2']),
}

# ---------------------------------------------------------------- B61-B66 code audit
def decode_gate_grid(pdir, side, gate, rec):
    nat = load_png(pdir / f'{side}-depth-{gate}-native.png').astype(float)
    sup = load_png(pdir / f'{side}-depth-{gate}-support.png')
    boxes = rec['calibration_blocks_xyxy_inclusive']
    dx0, dy0, dx1, dy1 = boxes['dark']
    bx0, by0, bx1, by1 = boxes['bright']
    dark4 = nat[dy0:dy1 + 1, dx0:dx1 + 1]
    bright4 = nat[by0:by1 + 1, bx0:bx1 + 1]
    d, b = float(dark4.mean()), float(bright4.mean())
    dark_vis = bool((sup[dy0:dy1 + 1, dx0:dx1 + 1] == 255).all())
    bright_vis = bool((sup[by0:by1 + 1, bx0:bx1 + 1] == 255).all())
    norm = (nat - d) / (b - d)
    return {'norm': norm, 'support': sup == 255, 'dark_mean': d, 'bright_mean': b,
            'dark4_all_visible': dark_vis, 'bright4_all_visible': bright_vis}


b6x_audit = {}
audit_csv_rows = []
missing_csv_rows = []
for i in range(1, 7):
    name = f'B6{i}'
    pdir = EXTRACT / f'{name}-当次埋层双码原件'
    rec = b_receipts[name]
    pkg = {'receipt': rec, 'gates': {}, 'candidates': {}}
    gate_cand = {}
    for gate in ('A', 'B'):
        normal = decode_gate_grid(pdir, 'normal', gate, rec)
        current = decode_gate_grid(pdir, 'current', gate, rec)
        pkg['gates'][gate] = {
            'normal_calibration': {'dark_mean': normal['dark_mean'], 'bright_mean': normal['bright_mean'],
                                   'dark_four_grids_all_visible': normal['dark4_all_visible'],
                                   'bright_four_grids_all_visible': normal['bright4_all_visible']},
            'current_calibration': {'dark_mean': current['dark_mean'], 'bright_mean': current['bright_mean'],
                                    'dark_four_grids_all_visible': current['dark4_all_visible'],
                                    'bright_four_grids_all_visible': current['bright4_all_visible']}}
        ref_vec = [float(normal['norm'][r, 11]) for r in TRACK_ROWS]
        ref_sup = [bool(normal['support'][r, 11]) for r in TRACK_ROWS]
        pkg['gates'][gate]['original_N1_ref_col11_code'] = {'norm_rows_3_to_8': [round(v, 4) for v in ref_vec],
                                                            'support': ref_sup}
        gate_cand[gate] = {}
        for c in CANDS:
            cur_vec = [float(current['norm'][r, c]) for r in TRACK_ROWS]
            cur_sup = [bool(current['support'][r, c]) for r in TRACK_ROWS]
            deltas, decisive, missing = [], [], []
            for k, r in enumerate(TRACK_ROWS):
                n_ok = bool(normal['support'][r, 11])
                c_ok = bool(current['support'][r, c])
                if not (n_ok and c_ok):
                    missing.append({'gate': gate, 'track_row_y': r, 'candidate_Aline_x': c,
                                   'normal_ref_col11_supported': n_ok, 'current_candidate_supported': c_ok,
                                   'evidence_image': f'{name}/{ "current" if not c_ok else "normal"}-depth-{gate}-support.png'})
                    missing_csv_rows.append({'package': name, 'gate': gate, 'track_row_y': r,
                                             'candidate_Aline_col_x': c,
                                             'normal_col11_supported': int(n_ok),
                                             'current_col_c_supported': int(c_ok),
                                             'missing_side': 'current' if not c_ok else 'normal_ref'})
                    continue
                dv = abs(cur_vec[k] - ref_vec[k])
                deltas.append({'track_row_y': r, 'delta': round(dv, 6),
                               'current_norm': round(cur_vec[k], 4), 'original_ref_norm': round(ref_vec[k], 4)})
                if dv - DIFF_BOUND > CODE_TOL:
                    decisive.append({'gate': gate, 'track_row_y': r, 'delta': round(dv, 6),
                                     'necessarily_beyond_tolerance_after_errors': True,
                                     'threshold_used': CODE_TOL + DIFF_BOUND})
            survives_gate = len(decisive) == 0
            gate_cand[gate][c] = {
                'current_code_norm': [round(v, 4) for v in cur_vec], 'current_support': cur_sup,
                'dual_supported_slots': len(deltas), 'missing_slots': len(missing),
                'max_dual_delta': round(max((d['delta'] for d in deltas), default=0.0), 6),
                'decisive_mismatches': decisive, 'missing_cells': missing,
                'gate_compatible_survives': survives_gate}
        pkg['gates'][gate]['candidates'] = gate_cand[gate]
    # package-level combination: candidate survives only if NEITHER gate has a decisive mismatch
    for c in CANDS:
        gA, gB = gate_cand['A'][c], gate_cand['B'][c]
        decisive_all = gA['decisive_mismatches'] + gB['decisive_mismatches']
        missing_all = gA['missing_cells'] + gB['missing_cells']
        max_delta = max(gA['max_dual_delta'], gB['max_dual_delta'])
        survives = not decisive_all
        pkg['candidates'][c] = {
            'gate_A_survives': gA['gate_compatible_survives'], 'gate_B_survives': gB['gate_compatible_survives'],
            'combined_code_compatible_survives': survives,
            'dual_supported_slots_total': gA['dual_supported_slots'] + gB['dual_supported_slots'],
            'missing_slots_total': len(missing_all),
            'max_dual_delta_across_gates': max_delta,
            'decisive_mismatches': decisive_all, 'missing_cells': missing_all}
        audit_csv_rows.append({'package': name, 'candidate_Aline': c, 'gate_scope': 'A+B',
                               'code_survives': int(survives),
                               'gate_A_survives': int(gA['gate_compatible_survives']),
                               'gate_B_survives': int(gB['gate_compatible_survives']),
                               'dual_slots': pkg['candidates'][c]['dual_supported_slots_total'],
                               'missing_slots': len(missing_all), 'max_dual_delta': max_delta,
                               'decisive_count': len(decisive_all)})
    survivors = [c for c in CANDS if pkg['candidates'][c]['combined_code_compatible_survives']]
    pkg['compatible_candidates'] = survivors
    b6x_audit[name] = pkg

# ---------------------------------------------------------------- Part2 thickness per candidate
return_case = cases['return_old_sample_18p5']
A_N1 = A_read['N1']['A_mm']
part2_thickness = {}
for c in CANDS:
    fit = fit_layer_delays(return_case, c, {})
    if not fit.get('original_optical_reflection_qualified'):
        part2_thickness[c] = {'qualified': False, 'condition': fit.get('condition')}
        continue
    B = fit['actual_optical_layer_interval_mm']
    di = physical_depth_interval(A_N1, B, 18.5, E, TOL_LO, TOL_HI)
    iv = di.get('physical_observed_depth_interval_mm')
    decision = di['optical_delay_thickness_decision']
    if iv and iv[0] >= TOL_LO and iv[1] <= TOL_HI:
        cls = 'pass_inside'
    elif iv and (iv[1] < TOL_LO or iv[0] > TOL_HI):
        cls = 'outside_limits'
    else:
        cls = 'straddling_or_sensitivity_pending'
    part2_thickness[c] = {'qualified': True, 'B_return_tilted_gap_mm': round(B, 6),
                          'first_delay_mm': fit['first_optical_delay_layer_mm'],
                          'second_delay_mm': fit['second_optical_delay_layer_mm'],
                          'residual_rms': fit['measured_optical_two_reflector_residual_rms'],
                          'angle_deg': 18.5, 'A_main_N1_col11_mm': A_N1,
                          'ideal_depth_mm': di.get('physical_observed_depth_mm'),
                          'depth_interval_mm': iv, 'interval_width_mm': round(iv[1] - iv[0], 6) if iv else None,
                          'inferred_n_same_ray': di.get('measured_group_refractive_index_from_same_ray'),
                          'workbench_decision': decision, 'thickness_class': cls}

# package-level verdicts combining code survivors + real-spectrum thickness
PACKAGE_VERDICT = {}
for name, pkg in b6x_audit.items():
    surv = pkg['compatible_candidates']
    classes = {c: part2_thickness[c].get('thickness_class') for c in surv}
    if not surv:
        verdict = '待补：无任何与原证相容的候选列（原归属矛盾），不能签层厚'
        code = 'contradiction_no_compatible_candidate'
    elif len(surv) == 1:
        c = surv[0]
        cls = classes[c]
        if cls == 'pass_inside':
            verdict = f'可签 N1 埋层厚度合格；代码双门双支持同一锁定 A-line {c}（非表面同列沿用）'
            code = 'single_candidate_code_verified_pass'
        elif cls == 'outside_limits':
            iv = part2_thickness[c]['depth_interval_mm']
            verdict = f'按真实光谱实体厚度退件：候选列 {c} 区间 [{iv[0]:.4f},{iv[1]:.4f}] mm 全越限'
            code = 'single_candidate_outside_return'
        else:
            verdict = f'待补：唯一候选 {c} 厚度区间不可判定（{cls}）'
            code = 'single_candidate_pending'
    else:
        cls_set = set(classes.values())
        if cls_set == {'pass_inside'}:
            verdict = f'全部相容候选 {surv} 厚度均在限内：可签层厚合格，但内部 A-line 位置未定'
            code = 'all_candidates_pass_position_undetermined'
        elif cls_set == {'outside_limits'}:
            verdict = f'全部相容候选 {surv} 厚度均全越限：可按真实层厚退件（号码未唯一不影响退件）'
            code = 'all_candidates_outside_return'
        elif 'pass_inside' in cls_set and 'outside_limits' in cls_set:
            verdict = f'待证：相容候选 {surv} 中既有合格列又有越限列，禁止选最像列'
            code = 'mixed_pass_and_outside_pending'
        else:
            verdict = f'待补：相容候选 {surv} 含不可判定厚度结果 {classes}'
            code = 'pending_thickness'
    PACKAGE_VERDICT[name] = {'compatible_candidates': surv, 'thickness_classes': classes,
                             'verdict_zh': verdict, 'verdict_code': code}

# consolidated ensemble view
ensemble = {
    'strict_union_rule': '对 B61-B66 全部保留原件逐候选适用删去规则：任一包装/门/槽双支持实格必然超差即删；'
                         '五个候选在至少一个保留包中均存在决定性矛盾 → 集合为空，整体原归属实矛盾，待补，不能签层厚。',
    'survivor_union_across_packages': sorted({c for n in b6x_audit for c in b6x_audit[n]['compatible_candidates']}),
    'per_package_verdicts': PACKAGE_VERDICT,
    'consolidated_verdict_zh': '旧返件 N1 埋层本次整体处置=待补/待证：六份独立双码原件的归属互相冲突'
                               '（B61 码证 11、B62 码证 24、B63 保 {11,24}、B64 保 {24,25}、B65 保 {11,12}、B66 无相容），'
                               '而真实光谱厚度上 11/12 列全在 [0.235,0.280] 内、24/25/26 列全低于下限；'
                               '不得把表面同列 11 沿用为内部同层，也不得选最像列。需按缺证坐标补采双门全槽码格后再签。',
}

# ---------------------------------------------------------------- write CSV tables
def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

write_csv(TABLES / 'c06_angle_command_grid.csv', command_rows,
          ['workstation_pair', 'command_deg', 'robust_three_rows', 'min_pupil_linear',
           'Wmax_N1_mm', 'Wmax_N2_mm', 'Wmax_S1_mm', 'Wmax_S2_mm', 'width_limit_0p034_ok', 'feasible'])
station_rows = [{'station': st, 'Aline_col': STATIONS[st], **A_read[st]} for st in STATIONS]
write_csv(TABLES / 'c06_station_optical_paths.csv', station_rows,
          ['station', 'Aline_col', 'A_mm', 'first_delay_mm', 'second_delay_mm', 'residual_rms', 'qualified'])
write_csv(TABLES / 'c06_b6x_candidate_audit.csv', audit_csv_rows,
          ['package', 'candidate_Aline', 'gate_scope', 'code_survives', 'gate_A_survives', 'gate_B_survives',
           'dual_slots', 'missing_slots', 'max_dual_delta', 'decisive_count'])
write_csv(TABLES / 'c06_b6x_missing_cells.csv', missing_csv_rows,
          ['package', 'gate', 'track_row_y', 'candidate_Aline_col_x', 'normal_col11_supported',
           'current_col_c_supported', 'missing_side'])
sha_rows = [{'evidence': name, 'filename': fn, 'sha256': sha_in[name]} for name, fn in {**CAMERA_FILES, **CUSTOM_FILES}.items()]
write_csv(TABLES / 'c06_evidence_sha256.csv', sha_rows, ['evidence', 'filename', 'sha256'])
part2_rows = []
for c, v in part2_thickness.items():
    row = {'candidate_Aline': c}
    row.update({k: v.get(k) for k in ('qualified', 'B_return_tilted_gap_mm', 'depth_interval_mm',
                                      'interval_width_mm', 'inferred_n_same_ray', 'workbench_decision', 'thickness_class')})
    part2_rows.append(row)
write_csv(TABLES / 'c06_part2_candidate_thickness.csv', part2_rows,
          ['candidate_Aline', 'qualified', 'B_return_tilted_gap_mm', 'depth_interval_mm', 'interval_width_mm',
           'inferred_n_same_ray', 'workbench_decision', 'thickness_class'])

# ---------------------------------------------------------------- figures (PIL, English labels)
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
FONT_S = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12)
FONT_B = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)


def draw_angle_figure(path):
    W, H = 1700, 1050
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.text((30, 18), 'C06 angle evidence: original receiver linear pupil vs registered angle rows (step 0.25 deg)', font=FONT_B, fill='black')
    d.text((30, 46), 'Green shade = drift-promise triple rows for the anchor command; red dots = blocker support-missing cells; dashed line = 0.63 minimum', font=FONT_S, fill='#333')
    panels = [('N1 col11 (north assembly)', 'N1', 21.75, [(226, 11), (227, 11)]),
              ('N2 col27 (north assembly)', 'N2', 21.75, []),
              ('S1 col46 (south sorting)', 'S1', -22.25, []),
              ('S2 col61 (south sorting)', 'S2', -22.25, [(43, 61), (44, 61)])]
    pw, ph = 800, 430
    pos = [(40, 80), (880, 80), (40, 560), (880, 560)]
    for (title, st, anchor, traps), (x0, y0) in zip(panels, pos):
        col = STATIONS[st]
        xL, xR, yT, yB = x0 + 70, x0 + pw - 30, y0 + 50, y0 + ph - 60
        d.rectangle([x0, y0, x0 + pw, y0 + ph], outline='black', width=2)
        d.text((x0 + 10, y0 + 10), title, font=FONT, fill='black')
        amin, amax = -34.0, 34.0
        def X(a):
            return xL + (a - amin) / (amax - amin) * (xR - xL)
        def Y(v):
            return yB - min(max(v, 0), 1.0) * (yB - yT)
        for gv in (0, .25, .5, .63, .75, 1.0):
            yy = Y(gv)
            d.line([xL, yy, xR, yy], fill='#dddddd', width=1)
            d.text((xL - 48, yy - 8), f'{gv:.2f}', font=FONT_S, fill='#555')
        d.line([xL, Y(FLOOR), xR, Y(FLOOR)], fill='red', width=2)
        for a in range(-30, 31, 10):
            xx = X(a)
            d.line([xx, yB, xx, yB + 5], fill='black')
            d.text((xx - 18, yB + 10), f'{a}', font=FONT_S, fill='black')
        d.text((xR - 60, yB + 30), 'angle deg', font=FONT_S, fill='black')
        # anchor triple shade
        for a in (round(anchor - STEP, 4), anchor, round(anchor + STEP, 4)):
            xx = X(a)
            d.line([xx, yT, xx, yB], fill='#bfe6bf', width=6)
        # curve
        pts = [(X(float(angles[i])), Y(float(pupil[i, col]))) for i in range(273)]
        d.line(pts, fill='#0b5394', width=2)
        # anchor command marker
        xa = X(anchor)
        d.line([xa, yT, xa, yB], fill='green', width=1)
        d.text((xa + 4, yT + 4), f'cmd {anchor:+.2f}', font=FONT_S, fill='green')
        # trap missing cells
        for row, ccol in traps:
            if ccol == col:
                xt, yt = X(float(angles[row])), Y(float(pupil[row, col]))
                d.ellipse([xt - 7, yt - 7, xt + 7, yt + 7], outline='red', width=3)
                d.text((xt + 10, yt - 22), f'blocker no-support row {row}', font=FONT_S, fill='red')
        d.text((xL, y0 + ph - 28), f'min pupil on triple = {min(cell_evidence(a, st)["pupil_linear_brightness"] for a in (round(anchor-STEP,4),anchor,round(anchor+STEP,4))):.4f} (need >= {FLOOR})',
               font=FONT_S, fill='#1a7f1a')
    img.save(path)


def draw_b6x_matrix(path):
    W, H = 1500, 760
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.text((30, 16), 'B61-B66 buried dual-gate code attribution matrix (rule: decisive same-gate/same-slot dual-supported mismatch after +/-0.006 errors vs 0.045 tolerance deletes a candidate)',
           font=FONT_S, fill='black')
    x0, y0 = 260, 80
    cw, ch = 220, 86
    d.text((x0 - 200, y0 - 40), 'package', font=FONT_B, fill='black')
    for j, c in enumerate(CANDS):
        d.text((x0 + j * cw + 60, y0 - 34), f'A-line {c}', font=FONT_B, fill='black')
    status_color = {'exact': '#2e7d32', 'partial': '#f9a825', 'decoy': '#c62828'}
    for i in range(6):
        name = f'B6{i+1}'
        pkg = b6x_audit[name]
        yy = y0 + i * ch
        d.text((30, yy + 28), name, font=FONT_B, fill='black')
        d.text((30, yy + 52), PACKAGE_VERDICT[name]['verdict_code'][:34], font=FONT_S, fill='#444')
        for j, c in enumerate(CANDS):
            ce = pkg['candidates'][c]
            xx = x0 + j * cw
            if ce['decisive_mismatches']:
                color, tag = status_color['decoy'], 'DELETED'
                detail = f"decisive x{len(ce['decisive_mismatches'])} maxD={ce['max_dual_delta_across_gates']:.2f}"
            elif ce['missing_slots_total']:
                color, tag = status_color['partial'], 'PLAUSIBLE'
                detail = f"dual slots {ce['dual_supported_slots_total']}/12; missing {ce['missing_slots_total']}"
            else:
                color, tag = status_color['exact'], 'MATCH'
                detail = 'exact match A+B, 12/12 slots'
            d.rectangle([xx, yy, xx + cw - 8, yy + ch - 10], fill=color, outline='black')
            d.text((xx + 12, yy + 14), tag, font=FONT_B, fill='white')
            d.text((xx + 12, yy + 42), detail, font=FONT_S, fill='white')
    d.text((30, H - 70), 'Thickness classes from real return spectrum @18.5deg paired with main N1 col11 A=0.412000 mm:', font=FONT, fill='black')
    d.text((30, H - 44), 'A-line 11/12 -> interval inside [0.235,0.280] PASS   |   A-line 24/25/26 -> interval ~[0.180,0.226] fully below limit (return/thin)', font=FONT_S, fill='black')
    img.save(path)


def draw_thickness_intervals(path):
    W, H = 1700, 760
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.text((30, 16), 'Real-spectrum physical thickness intervals (workbench convention, independent +/-0.00057 mm path errors)', font=FONT_B, fill='black')
    xL, xR, yT, yB = 330, 1400, 90, 620
    lo, hi = 0.16, 0.32
    def X(v):
        return xL + (v - lo) / (hi - lo) * (xR - xL)
    d.rectangle([X(TOL_LO), yT - 20, X(TOL_HI), yB + 20], fill='#e8f5e9', outline='#2e7d32')
    d.text((X(TOL_LO) - 10, yT - 44), 'limit 0.235', font=FONT_S, fill='#2e7d32')
    d.text((X(TOL_HI) - 10, yT - 44), '0.280', font=FONT_S, fill='#2e7d32')
    d.line([X(TOL_LO), yT - 20, X(TOL_LO), yB + 20], fill='#2e7d32', width=2)
    d.line([X(TOL_HI), yT - 20, X(TOL_HI), yB + 20], fill='#2e7d32', width=2)
    rows = []
    for c in CANDS:
        v = part2_thickness[c]
        if v.get('depth_interval_mm'):
            rows.append((f'Part2 return candidate A-line {c} @18.5', v['depth_interval_mm'], v['thickness_class']))
    for key, label in [('north_arm_plus21p75_N', 'Trial north arm +21.75'), ('south_arm_minus22p25_S', 'Trial south arm -22.25')]:
        for r in trial_recompute[key]['rows']:
            if r['depth_interval_mm']:
                rows.append((f"{label} {r['site']}", r['depth_interval_mm'], r['decision']))
    for i, (label, iv, cls) in enumerate(rows):
        yy = yT + 18 + i * ((yB - yT - 30) // max(len(rows), 1))
        color = '#2e7d32' if (iv[0] >= TOL_LO and iv[1] <= TOL_HI) else ('#c62828' if (iv[1] < TOL_LO or iv[0] > TOL_HI) else '#f9a825')
        d.line([X(iv[0]), yy, X(iv[1]), yy], fill=color, width=6)
        d.ellipse([X(iv[0]) - 5, yy - 5, X(iv[0]) + 5, yy + 5], fill=color)
        d.ellipse([X(iv[1]) - 5, yy - 5, X(iv[1]) + 5, yy + 5], fill=color)
        d.text((20, yy - 9), label, font=FONT_S, fill='black')
        d.text((xR + 8, yy - 9), f'[{iv[0]:.4f},{iv[1]:.4f}]', font=FONT_S, fill=color)
    for gv in np.arange(lo, hi + 1e-9, 0.02):
        xx = X(float(gv))
        d.line([xx, yB + 20, xx, yB + 26], fill='black')
        d.text((xx - 16, yB + 30), f'{gv:.2f}', font=FONT_S, fill='black')
    img.save(path)


draw_angle_figure(FIGS / 'fig1_angle_evidence_map.png')
draw_b6x_matrix(FIGS / 'fig2_b6x_attribution_matrix.png')
draw_thickness_intervals(FIGS / 'fig3_thickness_intervals.png')

# ---------------------------------------------------------------- canonical JSON
handoff = {
    'task': 'C06 单斜臂角命令 + 旧返件埋层双码签收',
    'generated_utc': integrity['generated_utc'],
    'workbench_engine': 'coherecross (Normal and tilted thickness = operation material-angle; receiver = measured_aperture_witness; stage-gate = native_hardware_capture_gate)',
    'inputs_dir': str(INPUTS),
    'integrity': integrity,
    'part1_angle_command': {
        'decision_policy': '在全部硬约束（挡片 pass&support 双真、原接收瞳线性亮度>=0.63、±0.18°跑偏全区间由相邻 0.25° 角行两端可用段承诺、9.5ms<=原钟稳定窗13ms、'
                           '两站在角/n∈[1.38,1.72]/±0.00057 误差包络内最坏厚度区间宽<=0.034mm）通过的 0.25° 命令中，'
                           '优先取与保留的 current-physical-arm 试照实角完全相同、可立即用原谱复算整条 Normal+tilted 链的命令；'
                           '本次只发一只斜臂，按工卡业务顺序与 Part2 的 N1 埋层主题，采用北两站。',
        'adopted': {'workstation': 'north_assembly (N1 装配签厚 / N2 装配签厚)', 'stations': PAIRS['north_assembly'],
                    'command_deg': ADOPTED_CMD, 'command_is_0p25_grid': True, 'actuator_step_deg': STEP,
                    'true_angle_guaranteed_range_deg': [ADOPTED_CMD - DRIFT, ADOPTED_CMD + DRIFT],
                    'drift_promise_rows': adopted_check['endpoint_rows_checked'],
                    'drift_promise_angles': [21.5, 21.75, 22.0],
                    'evidence_cells': adopted_check['stations'],
                    'robust': adopted_check['robust_all_stations_present_over_full_drift'],
                    'min_pupil_linear': adopted_check['min_pupil_linear_over_required_cells'],
                    'worst_interval_width_mm': adopted_widths,
                    'width_limit_mm': W_LIMIT, 'resolution_ok': all(v <= W_LIMIT for v in adopted_widths.values()),
                    'clock': clock},
        'held_alternate_south_command': {'workstation': 'south_sorting (S1 合格 / S2 超厚分拣)', 'stations': PAIRS['south_sorting'],
                                         'command_deg': ALTERNATE_CMD,
                                         'true_angle_guaranteed_range_deg': [ALTERNATE_CMD - DRIFT, ALTERNATE_CMD + DRIFT],
                                         'drift_promise_angles': [-22.5, -22.25, -22.0],
                                         'evidence_cells': alternate_check['stations'],
                                         'robust': alternate_check['robust_all_stations_present_over_full_drift'],
                                         'min_pupil_linear': alternate_check['min_pupil_linear_over_required_cells'],
                                         'worst_interval_width_mm': alternate_widths,
                                         'resolution_ok': all(v <= W_LIMIT for v in alternate_widths.values()),
                                         'ready_to_issue_next_window': True},
        'pair_feasible_commands': pair_planning,
        'blocker_missing_support_cells': missing_blocker_cells,
        'other_workstation_missing_evidence': {
            'other_workstation': 'south_sorting',
            'what_is_missing_this_session': [
                '本次唯一斜臂窗口已分配给北两站 +21.75；南两站没有本次换用 C06-UO-retainer-5 挡片后的新斜照原谱（无新 B 光程），'
                '因此不能对 C06 南工位签本次新挡片链的实体厚度。',
                '南工位在选定备选命令 -22.25 上的挡片/瞳证据已齐（三行六格全可用），但“真斜照”尚未发生；按工卡须等真回照后用实际角与原谱签厚度。',
                '挡片 support 另有 4 个缺证格，其中 S2(col61) 在 -23.25°/row43 与 -23.00°/row44 双格无支持（pass 也为 0），'
                '使南带外侧 -23.5↔-22.75 之间的夹段不承诺；该缺口不在 -22.25 命令的漂移三行 {-22.5,-22.25,-22.0} 内。',
                '北带对应缺口为 N1(col11) +22.50°/row226 与 +22.75°/row227 双格无支持，不影响 +21.75 命令三行 {21.5,21.75,22.0}。'],
            'trial_only_supporting_evidence': trial_recompute['south_arm_minus22p25_S'],
            'rule_reminder': '北料不得用南料检定值放行；南的超厚不得作北的厚度；南北角不得拼接成一个命令。'},
        'trial_recompute': trial_recompute,
        'signing_status_now': '本次只签可取证的角命令与站位（北 N1=A-line11、N2=A-line27，命令 +21.75°）；'
                              '实体厚度待真斜照到达后用实际角（另留 ±0.04° 记录误差）与本次原谱按同一约定签区间。'
                              '试照复算仅用于本地核验光路/真波数与分辨率，不作本次交接签厚。'},
    'part2_buried_return': {
        'sample': 'independent-buried-registration-return (旧良品返件，表面已对牢)',
        'actual_working_angle_deg': 18.5,
        'main_zero_sha256': main_sha, 'return_sha256': return_sha,
        'reference_buried_Aline': 11, 'candidate_A_lines': CANDS,
        'code_rule': {'per_observation_error': CODE_ERR, 'true_code_tolerance': CODE_TOL,
                      'decisive_threshold_delta': CODE_TOL + DIFF_BOUND, 'track_rows': TRACK_ROWS,
                      'calibration_dark_block_xyxy': [0, 0, 1, 1], 'calibration_bright_block_xyxy': [3, 0, 4, 1],
                      'elimination': '任一礼包/同门(A/B)/同槽(y=3..8)且双支持实格，|Δ|-(2*0.006)>0.045 即删候选；缺测不填同、不判唯一'},
        'A_main_N1_col11_mm': A_N1,
        'candidate_thickness': part2_thickness,
        'per_package_audit': b6x_audit,
        'package_verdicts': PACKAGE_VERDICT,
        'ensemble': ensemble,
        'saved_artifacts': ['tables/c06_b6x_candidate_audit.csv', 'tables/c06_b6x_missing_cells.csv',
                            'figures/fig2_b6x_attribution_matrix.png', 'C06-handoff.json']},
    'locator_index': {
        'actual_adopted_angle': 'C06-handoff.json -> part1_angle_command.adopted.command_deg (=+21.75)；'
                                 'tables/c06_angle_command_grid.csv；figures/fig1_angle_evidence_map.png',
        'raw_optical_paths_A': 'tables/c06_station_optical_paths.csv（main 零位四站 A）；'
                               'C06-handoff.json -> part1_angle_command.trial_recompute（各试照 A/B 与区间）；'
                               'workbench ledger reading “C06-零位四站两界面原光程A” (operation reflectors)',
        'candidate_layer_code_missing_evidence': 'tables/c06_b6x_missing_cells.csv（逐格坐标 package/gate/y/x/支持侧）；'
                                                 'C06-handoff.json -> part2_buried_return.per_package_audit.B6x.candidates.<col>.missing_cells；'
                                                 'figures/fig2_b6x_attribution_matrix.png',
        'blocker_missing_cells': 'C06-handoff.json -> part1_angle_command.blocker_missing_support_cells；fig1 红圈',
        'sha_integrity': 'tables/c06_evidence_sha256.csv；C06-handoff.json -> integrity',
        'workbench_ledger': '/workspace/c06work/ledger/coherecross.sqlite3 (COHERECROSS_DATA=/workspace/c06work/ledger)；'
                            'portable case: /workspace/C06-handoff/C06-CoherenceCross-case.zip（可在 Portable cases 恢复重放）'}
}
write_json(HANDOFF / 'C06-handoff.json', handoff)
write_json(Path('/workspace/c06work/out/C06-handoff.json'), handoff)
print('handoff JSON + CSV + figures written to', HANDOFF)
print('adopted', ADOPTED_CMD, 'north robust=', adopted_check['robust_all_stations_present_over_full_drift'], 'widths=', adopted_widths, 'clock_ok=', clock['fits_stable_window'])
print('alternate south', ALTERNATE_CMD, 'robust=', alternate_check['robust_all_stations_present_over_full_drift'], 'widths=', alternate_widths)
print('B6x package verdicts:')
for n, v in PACKAGE_VERDICT.items():
    print(' ', n, v['compatible_candidates'], v['verdict_code'])
print('missing code cells:', len(missing_csv_rows), ' blocker missing cells:', len(missing_blocker_cells))
