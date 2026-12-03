"""Exercise exact passive camera originals with the offline Python wheel lock."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from coherecross.archive import open_spectra
from coherecross.web import create_app


ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'coherecross'/'fixtures'
CHECKS={
    'layered': [
        ('section',{},'originally_admitted_Aline_sources'),
        ('aline',{'Aline_station':11},'sampled_native_delay_profile'),
        ('native-word',{'Aline_station':11,'native_spectral_channel':120},'native_unsigned_real_camera_code'),
        ('detector-support',{},'native_camera_support_original_bins'),
        ('detector-sampling',{},'maximum_guarded_full_camera_optical_depth_mm'),
        ('reflectors',{},'measured_native_camera_layer_delay_sites'),('ridge',{},'original_reflectance_interfaces'),
        ('spacing',{},'actual_optical_interface_pair_measured_count'),('region-statistics',{},'physically_observed_pixels_in_selected_optical_region'),
        ('region-histogram',{},'actual_native_optical_depth_histogram'),('receiver',{},'actual_receiver_angle_mark_count'),
        ('stage-gate',{},'original_detector_stable_state_ms'),
        ('material-angle',{},'ordinary_reported_matched_angle_material_depths','tilted')],
    'dispersion':[('dispersion-correction',{'ordinary_spectral_background':'recorded baseline'},'physical_independent_paired_held_reflectors')],
    'axial':[('delay-repeat',{},'maximum_original_axial_calibration_error_mm')],
    'instrument':[
        ('dark',{},'native_independent_dark_originals'),('gain',{},'held_camera_gain_original_comparison'),
        ('wavenumber-fit',{},'independent_wavelength_calibration_camera_observations'),
        ('axial-resolution',{},'qualified_independent_point_count'),('sensitivity',{},'native_detector_depth_response_verified'),
        ('signed-mirror',{},'native_quadrature_held_image_sign_rejection'),('dispersion-hold',{},'independent_phase_transfer_held_comparisons'),
        ('phase-clock',{},'original_real_quadrature_capture_skew_microseconds'),('step-calibration',{},'independently_observed_native_optical_scale_held_points'),
        ('stage-encoder',{},'original_independent_encoder_camera_sha256'),('motion-hold',{},'original_timed_holdout_axial_witnesses'),
        ('attenuation',{},'native_laminate_attenuation_depth_models'),('polarization',{},'native_depth_resolved_coherent_polarization_sites'),
        ('focus-hold',{},'separately_held_original_focal_responses'),('photon-calibration',{},'independently_held_detector_photon_transfer_observations'),
        ('ruler-calibration',{},'independently_confirmed_actual_front_plane_ruler_reads'),('ghost-stability',{},'actual_sampled_ghost_repeatability_with_optically_blocked_path'),
        ('analyzer-held',{},'optical_original_held_analyzer_output_tests')],
    'volume':[
        ('volume-en-face',{},'measured_volume_projection_sample_count'),('volume-plane',{},'native_volume_interface_observations'),
        ('volume-zones',{'measured_optical_volume_depth_slab_mm':[.55,.65]},'native_en_face_original_zone_qualification_observations'),
        ('repeat-compound',{},'independently_sampled_qualified_repeat_pixels'),('repeat-disagreement',{},'observed_native_repeat_frame_disagreement')],
    'lateral':[('lateral-edge',{},'actual_native_fitted_optical_edge_scan_observations'),
               ('objective-compare',{},'native_objective_lateral_comparison_on_original_targets','lateral-second')]
}


def positive(response,expected=(200,201)):
    if response.status_code not in expected:
        raise AssertionError(f'{response.request.method} {response.request.path} {response.status_code}: {response.get_data(as_text=True)[:280]}')
    return response.get_json()


def handle_tests(session,opened):
    rows=[]
    detailed={}
    for fixture,tests in CHECKS.items():
        camera=opened[fixture]
        for check in tests:
            name,settings,key,*secondary=check
            other=opened[secondary[0]] if secondary else None
            payload={'operation':name,'controls':settings,'secondary':other['id'] if other else None}
            response=positive(session.post('/api/originals/'+camera['id']+'/measure',json=payload))
            assert response['measurement']==name and response['native_camera_original_sha256']==camera['sha256']
            source=response['optical_observation']
            value=source[key]
            assert value is not None and value is not False and (not isinstance(value,list) or bool(value)), name
            observed=len(value) if isinstance(value,(list,str)) else value
            rows.append({'ordinary_path':name,'original_name':fixture,'ordinary_output_field':key,'native_verified_output_value_or_count':observed,
                         'original_sha256':camera['sha256']})
            detailed[name]=source
    return rows,detailed


def verify_material(capacity_dir,session,opened):
    if capacity_dir is None:
        return None
    root=Path(capacity_dir)
    names=['straight-reference-twin.zip','measured-turn-reference-low-angle.zip','measured-negative-angle.zip',
           'measured-short-positive-angle.zip','independent-buried-registration-return.zip']
    imported={}
    for name in names:
        raw=(root/name).read_bytes()
        status=positive(session.post('/api/originals',data={'archive':(BytesIO(raw),name)},content_type='multipart/form-data'))
        imported[name]=status['original']
    direct=(root/'straight-reference-main.zip').read_bytes()
    twin=(root/names[0]).read_bytes()
    first=open_spectra(direct)
    second=open_spectra(twin)
    assert first.source.members==second.source.members and len(first.source.members)==7
    assert sha256(direct).hexdigest()==opened['layered']['sha256']
    base=opened['layered']['id']
    def match(second,settings={}):
        payload={'operation':'material-angle','controls':settings,'secondary':second['id']}
        return positive(session.post('/api/originals/'+base+'/measure',json=payload))['optical_observation']['ordinary_reported_matched_angle_material_depths']
    transfer=imported['independent-buried-registration-return.zip']
    material_tolerance={'minimum_accepted_material_height_mm':.235,'maximum_accepted_material_height_mm':.280}
    ordinary=match(transfer,material_tolerance)
    original_port=match(transfer,{**material_tolerance,'original_ordinary_registered_surface_line_pairs':{'N1':[11,24]}})
    assert ordinary[0]['first_optical_original_Aline']==ordinary[0]['declared_second_ordinary_front_surface_Aline']==11
    assert ordinary[0]['optical_delay_thickness_decision']=='measured entire physical interval lies inside material tolerance'
    assert original_port[0]['optical_delay_thickness_decision']=='measured entire physical interval lies outside material tolerance'
    return {'first_seven_native_member_sha256':first.source.signatures,'actual_primary_side_Aline_return_default':ordinary[0],
            'independently_selected_actual_optical_buried_return_Aline':original_port[0],
            'physically_observed_ordinary_alternative_receiver_angles':{name:match(imported[name]) for name in names[1:-1]},
            'normal_positive_angle_function':match(opened['tilted'])}


def main():
    capacity=Path(sys.argv[1]) if len(sys.argv)>1 else None
    with TemporaryDirectory(prefix='coherecross-native-ledger-') as work:
        current=create_app(Path(work)/'original').test_client()
        opened={}
        for fixture in ('layered','tilted','instrument','axial','dispersion','volume','lateral','lateral-second'):
            opened[fixture]=positive(current.post('/api/examples/'+fixture))['original']
        rows,detailed=handle_tests(current,opened)
        key=opened['layered']['id']
        archive=opened['layered']['sha256']
        data=(FIXTURES/opened['layered']['filename']).read_bytes()
        inspected=positive(current.post('/api/originals/check',data={'archive':(BytesIO(data),'check-original.zip')},content_type='multipart/form-data'))
        assert inspected['exact_unretained_optical_source_sha256']==archive and inspected['native_camera_qualified_original_Aline_count']==72
        saved=positive(current.post('/api/originals/'+key+'/readings',json={'operation':'section','title':'Retained through independent cold reopen','controls':{}}))['reading']
        reading=saved['id']
        verified=positive(current.get('/api/originals/'+key+'/verify'))
        assert verified['verified_original_archive_sha256']==archive and len(verified['verified_native_optical_original_members'])==7
        assert verified['verified_retained_native_optical_readings'][0]['exact_native_optical_reading_sha256']==saved['sha256']
        figure=current.get('/api/readings/'+reading+'/figure?download=1')
        assert figure.status_code==200 and Image.open(BytesIO(figure.data)).size==(960,600)
        csv=current.get('/api/readings/'+reading+'/table')
        assert csv.status_code==200 and archive.encode() in csv.data and b'original_camera_sample_physically_supported' in csv.data
        expected=current.get('/api/originals/'+key+'/download')
        assert sha256(expected.data).hexdigest()==archive
        replay=positive(current.post('/api/readings/'+reading+'/verify',json={}))
        portable=current.get('/api/originals/'+key+'/package')
        assert replay['exact_conserved_evidence_and_result_fields'] and portable.status_code==200
        replaced=create_app(Path(work)/'restored').test_client()
        restored=positive(replaced.post('/api/packages',data={'archive':(BytesIO(portable.data),'archived-case.zip')},content_type='multipart/form-data'))
        assert restored['restored_optical_readings']==1 and restored['new_native_original_packages']==1
        exact=positive(replaced.get('/api/readings/'+reading))
        assert exact==saved
        second=positive(replaced.post('/api/readings/'+reading+'/verify',json={}))
        assert second['exact_conserved_evidence_and_result_fields'] and replaced.get('/api/originals/'+key+'/download').data==expected.data
        physical=verify_material(capacity,current,opened)
        print(json.dumps({'python':sys.version,'ordinary_operations':rows,'actually_verified_ordinary_count':len(rows),
                          'retained_saved_reading_id':reading,'retained_saved_original_sha256':archive,
                          'native_input_validated_before_storage':True,'native_original_in_ledger_exact_integrity_audit':verified,
                          'rendered_figure_bytes':len(figure.data),'exported_CSV_bytes':len(csv.data),
                          'independent_portable_original_and_reading_exact_reopen':restored,'saved_reading_exact_field_replay':second,
                          'held_dispersion_real_original':detailed['dispersion-correction'],'actual_capacity_same_original_replay':physical},
                         indent=2,allow_nan=False))


if __name__=='__main__':
    main()
