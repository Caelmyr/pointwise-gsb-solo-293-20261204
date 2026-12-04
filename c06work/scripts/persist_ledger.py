#!/usr/bin/env python3
"""Persist C06 originals and named readings into a CoherenceCross ledger, export a
portable case package, and prove restore + exact replay round-trips."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, '/workspace')

from coherecross.ledger import OpticalLedger
from coherecross.reporting import verify_saved_optical_replay
from coherecross import exchange

INPUTS = Path('/workspace/data/c06-angle-inputs')
HANDOFF = Path('/workspace/C06-handoff')
LEDGER_DIR = Path('/workspace/c06work/ledger')
SRC_COPY = HANDOFF / 'source-inputs'
SRC_COPY.mkdir(parents=True, exist_ok=True)

CAMERA_FILES = {
    'main_zero': 'straight-reference-main.zip',
    'arm_north': 'current-physical-arm-north.zip',
    'arm_south': 'current-physical-arm-south.zip',
    'return_sample': 'independent-buried-registration-return.zip',
    'pos20': 'measured-positive-angle.zip',
    'neg20': 'measured-negative-angle.zip',
    'low4': 'measured-turn-reference-low-angle.zip',
}

ledger = OpticalLedger(str(LEDGER_DIR))

# copy every input original + work card into the self-contained handoff bundle
for fn in list(CAMERA_FILES.values()) + [
        '同次接收臂挡片原件.zip'] + [f'B6{i}-当次埋层双码原件.zip' for i in range(1, 7)] + ['工卡.md']:
    shutil.copy2(INPUTS / fn, SRC_COPY / fn)

ids = {}
for key, fn in CAMERA_FILES.items():
    raw = (INPUTS / fn).read_bytes()
    note = f'C06 移交原件 {fn}（SHA-256 见 tables/c06_evidence_sha256.csv）'
    meta, created = ledger.upload(raw, fn, note=note, role='camera')
    ids[key] = meta['id']
    print(f'upload {key:14s} {meta["id"]} created={created} sha={meta["sha256"][:16]}')

main_id = ids['main_zero']
TOL = {'minimum_accepted_material_height_mm': 0.235, 'maximum_accepted_material_height_mm': 0.280}

readings_spec = [
    ('C06-01 零位主袋 四站两界面原光程A（native wavenumber 原谱拟合）', 'reflectors', {}, None),
    ('C06-02 零位 Receiver aperture 273角行x72 A-line 线性瞳亮（阈值0.63）', 'receiver', {}, None),
    ('C06-03 原钟门图 稳定接触13ms 容纳 曝光+触发9.5ms', 'stage-gate', {}, None),
    ('C06-04 北N1(11)/N2(27) Normal+tilted 试照复算 实角+21.75（本次采用命令同角）',
     'material-angle', {**TOL, 'original_ordinary_registered_surface_line_pairs': {'N1': [11, 11], 'N2': [27, 27]}}, ids['arm_north']),
    ('C06-05 南S1(46)/S2(61) Normal+tilted 试照复算 实角-22.25（备选命令；S2全区间超厚）',
     'material-angle', {**TOL, 'original_ordinary_registered_surface_line_pairs': {'S1': [46, 46], 'S2': [61, 61]}}, ids['arm_south']),
    ('C06-06 旧返件 实角18.5 表面同列N1=11对照（表面同列不得沿用为内部同层）',
     'material-angle', {**TOL, 'original_ordinary_registered_surface_line_pairs': {'N1': [11, 11], 'N2': [27, 27]}}, ids['return_sample']),
    ('C06-07 旧+20度角照 核旧光学路径与真波数（N1/N2）',
     'material-angle', TOL, ids['pos20']),
    ('C06-08 旧-20度角照 核旧光学路径与真波数（S1/S2）',
     'material-angle', TOL, ids['neg20']),
    ('C06-09 近零+4度转照 浅角厚度分辨不足对照',
     'material-angle', TOL, ids['low4']),
]

saved = []
for title, op, controls, sec in readings_spec:
    reading, created = ledger.save(main_id, op, controls, sec, title)
    saved.append({'title': title, 'reading_id': reading['id'], 'sha256': reading['sha256'],
                   'operation': op, 'secondary': sec, 'created_new': created})
    print(f'save {reading["id"]} new={created} {op:15s} {title[:46]}')

# exact replay verification for every saved reading
replay_report = []
for item in saved:
    rep = verify_saved_optical_replay(ledger, item['reading_id'], {})
    replay_report.append({'reading_id': item['reading_id'], 'title': item['title'],
                          'fields_recomputed': rep['total_actual_optical_fields_recomputed'],
                          'largest_numeric_difference': rep['native_replayed_largest_precise_numeric_difference'],
                          'exact_conserved': rep['exact_conserved_evidence_and_result_fields'],
                          'mismatch_count': rep['actual_saved_optical_reading_replay_mismatch_count']})
    print('replay', item['reading_id'], 'exact=', rep['exact_conserved_evidence_and_result_fields'],
          'maxdiff=', rep['native_replayed_largest_precise_numeric_difference'])

audit = ledger.audit_evidence(main_id)
print('audit main readings:', len(audit['verified_retained_native_optical_readings']),
      'members:', len(audit['verified_native_optical_original_members']))
print('health:', ledger.health())

# export portable case (includes main + all referenced secondaries + all C06 readings)
pkg = exchange.package(ledger, main_id, None)
pkg_path = HANDOFF / 'C06-CoherenceCross-case.zip'
pkg_path.write_bytes(pkg)
print('portable package', pkg_path, len(pkg), 'bytes sha=', __import__('hashlib').sha256(pkg).hexdigest()[:16])

# round-trip restore into a fresh ledger and verify
with tempfile.TemporaryDirectory(prefix='c06-restore-') as tmp:
    restored = OpticalLedger(tmp)
    result = exchange.restore(restored, pkg)
    print('restore roundtrip:', result)
    rid = saved[3]['reading_id']
    doc = restored.read(rid)
    rep2 = verify_saved_optical_replay(restored, rid, {})
    print('restored reading reopen:', doc['display'][:40], 'replay exact=', rep2['exact_conserved_evidence_and_result_fields'])
    assert result['restored_optical_readings'] == len(saved)
    assert result['new_native_original_packages'] == len(CAMERA_FILES)
    assert rep2['exact_conserved_evidence_and_result_fields']

(HANDOFF / 'ledger-persistence.json').write_text(json.dumps(
    {'ledger_dir': str(LEDGER_DIR), 'main_original_id': main_id, 'original_ids': ids,
     'saved_readings': saved, 'replay': replay_report,
     'audit_reading_count': len(audit['verified_retained_native_optical_readings']),
     'portable_package': str(pkg_path), 'portable_package_sha256': __import__('hashlib').sha256(pkg).hexdigest(),
     'restore_roundtrip_ok': True}, indent=1, ensure_ascii=False))
print('DONE ledger persistence + portable case')
