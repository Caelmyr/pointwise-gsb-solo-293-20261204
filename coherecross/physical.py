"""Relate measured optical path delays to separately supported material geometry and fixture state."""

import math
import numpy as np

from .archive import native_camera_plane
from .reconstruction import fit_layer_delays,measured_named_layer_delays
from .schema import as_id,finite,mapping,ordered,require,setting,whole


def _material_error(case,settings):
    standard=case.source.manifest.get('independently_calibrated_axial_path_bound_mm',.00057)
    return setting(settings,'independently_measured_optical_delay_error_mm',standard,.000001,.10)


def measured_aperture_witness(case,settings):
    asset=settings.get('independent_receiver_aperture_image','calibration/physical-receiver-aperture-photo.png')
    wave=native_camera_plane(case.source.asset(asset)).astype(float)/65535.
    raw=case.source.manifest.get('optical_surface_aperture_angles_deg_at_original_rows')
    degrees=np.asarray([finite(item,'Original actual pupil calibration angle in degrees',-70.,70.)
                        for item in ordered(raw,'Original independent angle marks across the aperture image',wave.shape[0],wave.shape[0])])
    require(wave.shape[1]==case.height,'Independent pupil image columns must represent the same lateral detector locations.')
    threshold=setting(settings,'native_open_optical_receiver_floor',.63,.001,.995)
    index=case.sites()
    if not index:
        index={'current':case.height//2}
    values=[]
    for row,tilt in zip(wave,degrees):
        locations={key:float(row[at]) for key,at in index.items()}
        values.append({'actual_independent_aperture_angle_degrees':float(tilt),'recorded_native_detector_site_aperture':locations,
                       'sites_with_physically_open_receiver':[key for key,intensity in locations.items() if intensity>=threshold]})
    return {'original_native_angle_pupil_image':asset,'native_aperture_source_sha256':case.source.signatures[asset],
            'actual_receiver_angle_mark_count':len(values),'native_open_pupil_limit':threshold,
            'physical_angle_to_original_receiver_observations':values,'original_measured_pupil_intensity':wave.tolist(),
            'measured_only_pixels':np.ones(wave.shape,dtype=bool).tolist()}


def native_hardware_capture_gate(case,settings):
    raw=case.source.document(settings.get('independent_stage_gate_reference','calibration/recorded-angle-actuator-contact-state.json'))
    image_path=settings.get('independent_stage_gate_monitor','calibration/independent-physical-camera-stage-gate.png')
    image=native_camera_plane(case.source.asset(image_path)).astype(float)/65535.
    card=mapping(raw.get('physical_coordinates_in_gate_original'),'Original monitor camera stage calibration')
    scale=finite(card.get('milliseconds_per_native_gate_pixel'),'Independently sampled timing picture milliseconds per column',.00001,1.e6)
    gate_low=setting(settings,'minimum_confirmed_camera_stage_flag_response',.55,.001,.99)
    first=whole(card.get('independent_clock_start_column'),'Original monitor first clock column',0,image.shape[1]-1)
    readings=[]
    for name in ('real_stable_contact_sensor_rows','measured_minimum_actuator_settling_sensor_rows'):
        options=ordered(card.get(name),'Native monitored stage timing rows',2,2)
        y0=whole(options[0],'First true camera gate row',0,image.shape[0]-1)
        y1=whole(options[1],'Inclusive last camera gate row',y0,image.shape[0]-1)
        pixels=np.mean(image[y0:y1+1,first:],axis=0)
        signal=pixels>=gate_low
        spans=np.flatnonzero(signal)
        if len(spans):
            run=np.split(spans,np.flatnonzero(np.diff(spans)>1)+1)
            length=max(map(len,run))
        else:
            length=0
        readings.append({'actually_recorded_native_gate_track':name,'observed_original_active_samples':int(signal.sum()),
                         'largest_continuously_observed_gate_duration_ms':length*scale,'physically_measured_first_gate_raster_column':int(spans[0])+first if len(spans) else None,
                         'physically_measured_last_gate_raster_column':int(spans[-1])+first if len(spans) else None})
    arms=whole(raw.get('installed_off_angle_physical_optical_arm_channels'),'Recorded physical optical angle receiver channels',0,6)
    stable=readings[0]['largest_continuously_observed_gate_duration_ms']
    move=readings[1]['largest_continuously_observed_gate_duration_ms']
    return {'native_independent_stage_gate_sha256':case.source.signatures[image_path],'read_native_gate_original':image_path,
            'original_installed_off_axis_arm_count':arms,'native_stage_and_detector_gate_witnesses':readings,
            'same_loaded_optical_stage_reposition_observed_available':stable>=move and move>0,
            'original_detector_stable_state_ms':stable,'independently_measured_optical_arm_settling_ms':move}


def measured_instrument_delay_repeats(case,controls):
    payload=case.source.document(case.calibration_member)
    reference=finite(payload.get('independent_known_delay_gap_mm'),'Independent actual optical gauge gap in millimeters',.001,20.)
    count=whole(controls.get('maximum_independent_axial_repeats',24),'Maximum independently captured delay calibration repeats',2,180)
    require(2<=case.height<=count,'Use a small actual repeated axial optical reference archive.')
    originals=[]
    for row in range(case.height):
        actual=fit_layer_delays(case,row,controls)
        measured=actual['actual_optical_layer_interval_mm']
        original_gap=measured-reference if measured is not None else None
        originals.append({'actual_independent_axial_repeat_Aline':row,'recorded_actual_optical_gauge_gap_mm':measured,
                          'true_separately_measured_reference_mm':reference,'original_optical_delay_offset_mm':original_gap,
                          'actual_original_spectral_fit_residual_rms':actual.get('measured_optical_two_reflector_residual_rms')})
    data=[abs(row['original_optical_delay_offset_mm']) for row in originals if row['original_optical_delay_offset_mm'] is not None]
    require(len(data)>=2,'The camera only captured one usable independent axial reference reading.')
    return {'actual_independently_observed_delay_rereadings':originals,'maximum_original_axial_calibration_error_mm':max(data),
            'independent_original_detector_calibration_sha256':case.source.archive_sha}


def physical_depth_interval(first,second,angle,optical_error,minimum,maximum):
    sine=abs(math.sin(math.radians(angle)))
    if first is None or second is None:
        return {'physical_observed_depth_mm':None,'physical_observed_depth_interval_mm':None,
                'optical_delay_thickness_decision':'insufficient actual optical receiver layer evidence'}
    if sine<=.004 or first**2<=second**2:
        return {'physical_observed_depth_mm':None,'physical_observed_depth_interval_mm':None,
                'optical_delay_thickness_decision':'degenerate recorded optical angle or layer delay'}
    require(first>optical_error and second>optical_error,'Select a material optical path beyond the instrument zero uncertainty.')
    ideal=math.sqrt(first**2-second**2)/sine
    lower=math.sqrt(max(0.,(first-optical_error)**2-(second+optical_error)**2))/sine
    upper=math.sqrt(max(0.,(first+optical_error)**2-(second-optical_error)**2))/sine
    if lower>maximum or upper<minimum:
        answer='measured entire physical interval lies outside material tolerance'
    elif upper-lower>.038:
        answer='too little measured optical sensitivity to establish the material depth'
    elif lower>=minimum and upper<=maximum:
        answer='measured entire physical interval lies inside material tolerance'
    else:
        answer='actual physical interval lies on both sides of tolerance'
    return {'physical_observed_depth_mm':ideal,'physical_observed_depth_interval_mm':[lower,upper],
            'measured_group_refractive_index_from_same_ray':first/ideal,'recorded_witness_angle_degrees':angle,
            'optical_delay_thickness_decision':answer}


def _corresponding_native_specimens(first,second):
    one=first.source.manifest.get('same_inert_specimen')
    two=second.source.manifest.get('same_inert_specimen')
    require(first.source.key!=second.source.key and isinstance(one,str) and one==two,'Choose independent optical observations of the same registered inert layered specimen.')
    return one


def ordinary_angle_dependent_layer_depth(first,second,settings):
    start=_corresponding_native_specimens(first,second)
    a=finite(first.source.manifest.get('independently_logged_actual_probe_tilt_degrees',0.),'Measured home receiver angle',-62.,62.)
    b=finite(second.source.manifest.get('independently_logged_actual_probe_tilt_degrees',0.),'Measured second receiver angle',-62.,62.)
    require(abs(a)<=.06 and abs(b)>.08,'Material thickness uses a documented normal-incidence primary exposure and a separate physically tilted exposure.')
    lower=setting(settings,'minimum_accepted_material_height_mm',.235,.001,200.)
    upper=setting(settings,'maximum_accepted_material_height_mm',.280,lower,200.)
    error=_material_error(first,settings)
    left=first.sites()
    right=second.sites()
    chosen=settings.get('original_ordinary_registered_surface_line_pairs')
    if chosen is not None:
        entries=mapping(chosen,'Physically declared corresponding front surface A-lines')
        left={}
        right={}
        for name,coords in entries.items():
            key=as_id(name,'Physical layer site identity')
            one,two=ordered(coords,'Two observed native camera A-line positions',2,2)
            left[key]=first.station(one)
            right[key]=second.station(two)
    require(bool(set(left)&set(right)),'The two original cameras require common documented frontal material sites.')
    rows=[]
    for name in left:
        if name not in right:
            continue
        first_optical=fit_layer_delays(first,left[name],settings)
        later_optical=fit_layer_delays(second,right[name],settings)
        a_depth=first_optical['actual_optical_layer_interval_mm']
        b_depth=later_optical['actual_optical_layer_interval_mm']
        calculated=physical_depth_interval(a_depth,b_depth,b,error,lower,upper)
        rows.append({'observed_registered_front_surface_layer_site':name,'first_optical_original_Aline':left[name],
                     'declared_second_ordinary_front_surface_Aline':right[name],'original_normal_optical_layer_gap_mm':a_depth,
                     'independent_tilted_optical_delay_mm':b_depth,'original_fit_spectral_residuals':[first_optical.get('measured_optical_two_reflector_residual_rms'),
                                                                                                   later_optical.get('measured_optical_two_reflector_residual_rms')],
                     **calculated})
    return {'actual_first_optical_camera_archive_sha256':first.source.archive_sha,'actual_second_optical_camera_archive_sha256':second.source.archive_sha,
            'same_inert_material':start,'verified_original_geometry_use':'corresponding declared normal and second surface stations in ordinary workbench',
            'optical_delay_error_bound_mm':error,'ordinary_reported_matched_angle_material_depths':rows,'current_physical_material_thickness_tolerance_mm':[lower,upper]}


def layer_delay_with_known_material_index(case,settings):
    received=measured_named_layer_delays(case,settings)
    original_index=case.source.manifest.get('independently_measured_group_index_at_camera_operating_spectrum')
    chosen=settings.get('original_group_index_at_camera_operating_spectrum',original_index)
    require(chosen is not None,'Enter an independently measured group index at the original camera spectrum.')
    value=finite(chosen,'Independent group index at the camera operating spectrum',1.,4.5)
    error=_material_error(case,settings)
    original_bound=case.source.manifest.get('independently_measured_group_index_absolute_error')
    chosen_error=settings.get('independently_measured_material_group_index_error',original_bound)
    require(chosen_error is not None,'Enter the associated independently measured group-index error bound.')
    ref=finite(chosen_error,'Independent absolute group-index error bound',0.,1.)
    require(value-ref>0.,'The independently measured material index must exceed its own uncertainty.')
    positions=[]
    for raw in received['measured_native_camera_layer_delay_sites']:
        interval=raw['actual_optical_layer_interval_mm']
        known=interval is not None
        estimate=interval/value if known else None
        bracket=[max(0.,interval-error)/(value+ref),(interval+error)/(value-ref)] if known else None
        positions.append({'original_material_station':raw['physical_material_station'],'native_measured_optical_delay_mm':interval,
                          'conditional_measured_physical_material_depth_mm':estimate,
                          'physically_supported_depth_range_given_independent_index_mm':bracket})
    return {'native_captured_index_calibration':value,'known_material_index_uncertainty':ref,'physical_material_thickness_at_optical_sites':positions}
