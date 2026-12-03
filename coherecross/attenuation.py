"""Measure depth attenuation against actual independent instrument and illumination witnesses."""

import numpy as np
from scipy.optimize import least_squares

from .axial import original_depth_sensitivity,_parabolic_position
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting


def _known_reflectance(case,controls):
    asset=controls.get('recorded_depth_attenuation_reference','calibration/independent-attenuation-reference.json')
    envelope=case.source.document(asset)
    entries=[]
    for item in ordered(envelope.get('native_reflectance_window_observations'),'Independently known reflection windows',2,200):
        row=mapping(item,'Known independent laminated reference section')
        interval=ordered(row.get('recorded_optical_delay_window_mm'),'Original physically recorded scattering window in mm',2,2)
        lo=finite(interval[0],'Original first optical reflectance delay in mm',-10.,10.)
        hi=finite(interval[1],'Original last optical reflectance delay in mm',lo+.001,10.)
        material=as_id(row.get('observed_material_reference_id'),'Original material transmission reference identity')
        entries.append({'station':case.station(row.get('original_camera_Aline')),'material':material,'lo':lo,'hi':hi,
                        'baseline':finite(row.get('independent_reference_linear_reflectance'),'Independent neutral reflector reference',.00001,1.),
                        'label':as_id(row.get('lens_and_reference_cohort'),'Fixed actual instrument and reference cohort')})
    return entries,asset


def _highest_depth_response(sections,station,low,high,floor):
    index=station-sections.sample_station_origin
    if not 0<=index<len(sections.data) or not sections.support[index]:
        return None
    source=np.abs(sections.data[index])
    select=np.flatnonzero((sections.axes>=low)&(sections.axes<=high))
    if len(select)<4:
        return None
    peak=int(select[np.argmax(source[select])])
    if source[peak]<floor or peak==select[0] or peak==select[-1]:
        return None
    return _parabolic_position(sections.axes,source,peak),float(source[peak])


def _detect_native_loss(section,reference,known_curve,controls):
    points=np.asarray(known_curve)
    baseline=float(reference['baseline'])
    threshold=setting(controls,'minimum_attenuation_observed_native_fringe',.002,.00001,.5)
    measured=_highest_depth_response(section,reference['station'],reference['lo'],reference['hi'],threshold)
    row={'observed_inert_attenuation_reference':reference['material'],'physical_attenuation_cohort':reference['label'],
         'original_camera_Aline':reference['station'],'native_measured_optical_delay_mm':None,'independently_calibrated_linear_return_relative':None,
         'measured_optical_attenuation_relative_dB':None}
    if measured is None:
        return {**row,'native_optical_attenuation_status':'coherent material camera reflection absent or outside native depth support'}
    depth,strength=measured
    if not points[0,0] <= depth <= points[-1,0]:
        return {**row,'native_measured_optical_delay_mm':depth,'native_optical_attenuation_status':'independent camera sensitivity unavailable at this measured depth'}
    response=float(np.interp(depth,points[:,0],points[:,1]))
    line_energy=(strength/response)**2
    attenuation=float(-10*np.log10(max(1.e-15,line_energy/baseline)))
    return {**row,'native_measured_optical_delay_mm':depth,'original_material_fringe_amplitude':strength,'sampled_instrument_sensitivity_at_measured_depth':response,
            'independently_calibrated_linear_return_relative':line_energy/baseline,'measured_optical_attenuation_relative_dB':attenuation,
            'native_optical_attenuation_status':'observed'}


def depth_compensated_reflectance(case,controls):
    witnessed,name=_known_reflectance(case,controls)
    correction=original_depth_sensitivity(case,controls)
    curve=correction['measured_optical_sensitivity_curve']
    observed=native_depth_section(case,{**controls,'optical_delay_visual_oversample':8})
    result=[_detect_native_loss(observed,item,curve,controls) for item in witnessed]
    return {'exact_independent_original_attenuation_card_sha256':case.source.signatures[name],
            'native_camera_mirror_reference_sha256':correction['original_mirror_position_file_sha256'],
            'detector_compensated_actual_laminate_reflectance_observations':result,
            'actual_observed_attenuation_count':sum(item['native_optical_attenuation_status']=='observed' for item in result)}


def _fitted_attenuation_slope(depth,loss):
    average=float(np.mean(depth))
    domain=depth-average
    matrix=np.column_stack([np.ones(len(depth)),domain])
    guess=np.linalg.lstsq(matrix,loss,rcond=None)[0]
    fit=least_squares(lambda p:matrix@p-loss,guess,loss='soft_l1',f_scale=.18,max_nfev=220)
    require(fit.success,'Independent physical attenuations do not admit a stable depth trend.')
    error=matrix@fit.x-loss
    return float(fit.x[0]),float(fit.x[1]),float(np.sqrt(np.mean(error**2))),average


def measured_material_attenuation_trend(case,controls):
    evidence=depth_compensated_reflectance(case,controls)
    sources=evidence['detector_compensated_actual_laminate_reflectance_observations']
    material_group_index=controls.get('independent_attenuation_coupon_group_index')
    if material_group_index is not None:
        material_group_index=finite(material_group_index,'Independent material group index for length scaling',1.,4.5)
    seen={}
    for item in sources:
        if item['native_optical_attenuation_status']=='observed':
            seen.setdefault(item['physical_attenuation_cohort'],[]).append(item)
    rows=[]
    for subject,values in sorted(seen.items()):
        if len(values)<3:
            rows.append({'optical_material_calibration_cohort':subject,'retained_independent_attenuation_sites':len(values),
                         'measured_attenuation_dB_per_delay_mm':None,'cohort_support':'requires three physically observed depths'})
            continue
        raw_x=np.asarray([row['native_measured_optical_delay_mm'] for row in values])
        y=np.asarray([row['measured_optical_attenuation_relative_dB'] for row in values])
        if np.ptp(raw_x)<.035:
            rows.append({'optical_material_calibration_cohort':subject,'retained_independent_attenuation_sites':len(values),
                         'measured_attenuation_dB_per_delay_mm':None,'cohort_support':'actual optical thickness span is insufficient'})
            continue
        level,trend,noise,center=_fitted_attenuation_slope(raw_x,y)
        rows.append({'optical_material_calibration_cohort':subject,'retained_independent_attenuation_sites':len(values),
                     'measured_attenuation_dB_per_delay_mm':trend,'observed_mean_delay_mm':center,'actual_attenuation_at_mean_delay_dB':level,
                     'measured_original_fit_error_RMS_dB':noise,'measured_roundtrip_loss_dB_per_mm_material':trend*material_group_index if material_group_index else None,
                     'actual_native_depth_range_mm':[float(np.min(raw_x)),float(np.max(raw_x))],'cohort_support':'observed'})
    return {'independent_attenuation_observation_sha256':evidence['exact_independent_original_attenuation_card_sha256'],
            'optical_material_length_conversion_group_index_from_original':material_group_index,'native_laminate_attenuation_depth_models':rows}


def material_optical_transmission_budget(case,controls):
    result=depth_compensated_reflectance(case,controls)
    minimum=setting(controls,'minimum_required_calibrated_inert_return_fraction',.10,.000001,1.)
    output=[]
    for datum in result['detector_compensated_actual_laminate_reflectance_observations']:
        optical=datum['independently_calibrated_linear_return_relative']
        if optical is None:
            status='independently measured original evidence unavailable'
        elif optical>=minimum:
            status='actual measured return meets original transmission budget'
        else:
            status='actual measured return below budget'
        output.append({'original_reflectance_site':datum['observed_inert_attenuation_reference'],
                       'recorded_camera_original_Aline':datum['original_camera_Aline'],
                       'independently_normalized_actual_return_fraction':optical,'physical_through_layer_reflectance_disposition':status})
    return {'independent_attenuation_metadata_sha256':result['exact_independent_original_attenuation_card_sha256'],
            'original_required_minimum_return_fraction':minimum,'native_compensation_transmission_budget_dispositions':output}
