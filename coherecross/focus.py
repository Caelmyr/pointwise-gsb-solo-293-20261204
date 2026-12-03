"""Quantify independent optical focus sweeps and held depth response of a passive imaging head."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .axial import point_metrics
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting


@dataclass(frozen=True)
class FocusSite:
    original: int
    delay: float
    position: float
    purpose: str
    identity: str
    instrument: str


def _focus_reference_sheet(case,controls):
    asset=controls.get('original_passive_focus_reference_positions','calibration/independent-passive-focus-sweep.json')
    instrument=case.source.document(asset)
    focus=[]
    used=set()
    for row in ordered(instrument.get('original_camera_focus_sweep_observations'),'Image originals with distinguishable independently observed focus',4,130):
        held=mapping(row,'Retained original passive lens focus witness')
        at=case.station(held.get('original_camera_Aline_index'))
        require(at not in used,'Use a different real camera observation for each actual lens focus measurement.')
        used.add(at)
        purpose=held.get('original_native_focal_standard_role')
        require(purpose in ('calibrate','held','visual'),'Provide actual independent original lens focus roles.')
        point=finite(held.get('observed_independent_mirror_optical_delay_mm'),'Actual scale of the isolated axial point reflector',-10.,10.)
        position=finite(held.get('actual_independent_micrometer_focus_position_mm'),'Measured physical focusing-head encoder position in mm',-150.,150.)
        identity=as_id(held.get('original_physical_focus_reference_id'),'Original optical focus witness identifier')
        fixture=as_id(held.get('independent_focus_position_scale_identity'),'Traceable focus stage scale reference identity')
        focus.append(FocusSite(at,point,position,purpose,identity,fixture))
    require(len({row.instrument for row in focus})==1,'Compare actually observed lens positions on the same independently calibrated focusing scale.')
    return focus,asset


def _native_axial_focus_metrics(case,controls,focus):
    depth=native_depth_section(case,{**controls,'optical_delay_visual_oversample':8,'native_station_interval':[focus.original,focus.original+1]})
    row={'source':focus.identity,'original_Aline':focus.original,'independently_recorded_focus_position_mm':focus.position,
         'original_physical_focus_sweep_role':focus.purpose,'exact_independent_focus_encoder':focus.instrument,
         'actual_native_camera_spectral_coverage':float(depth.measured_coverage[0]),'independently_measured_optical_delay_of_reference_mm':focus.delay}
    if not depth.support[0]:
        return {**row,'original_focus_mirror_qualified':False,'measured_point_amplitude':None}
    region=setting(controls,'original_optical_focus_point_search_radius_mm',.019,.002,.10)
    threshold=setting(controls,'minimum_original_optical_focus_reflector_SNR',12.,2.,1000.)
    metrics=point_metrics(depth.axes,abs(depth.data[0]),focus.delay,region,max(.058,region*2),threshold,depth.signed_by_original_quadrature)
    return {**row,'original_focus_mirror_qualified':metrics['actual_center_mm'] is not None,
            'measured_optical_focus_point_width_mm':metrics.get('measured_optical_amplitude_FWHM_mm'),
            'measured_point_amplitude':metrics.get('estimated_point_amplitude'),
            'actual_observed_focus_mirror_position_mm':metrics['actual_center_mm'],
            'actual_native_focus_camera_SNR':metrics.get('coherent_signal_to_noise_ratio')}


def independently_observed_original_focus_sweep(case,controls):
    measured,asset=_focus_reference_sheet(case,controls)
    focus=[_native_axial_focus_metrics(case,controls,item) for item in measured]
    sweep=sorted(focus,key=lambda row:row['independently_recorded_focus_position_mm'])
    valid=[row for row in sweep if row['original_focus_mirror_qualified']]
    if valid:
        sharpest=max(valid,key=lambda row:row['measured_point_amplitude'])
        largest=sharpest['independently_recorded_focus_position_mm']
    else:
        largest=None
    return {'actual_native_lens_focus_sweep_file_sha256':case.source.signatures[asset],'optical_focus_native_mirror_observations':sweep,
            'highest_measured_coherent_focus_return_position_mm':largest}


def _fit_original_mirror_focus(x,measured):
    require(len(set(x))>=4 and np.ptp(x)>.025,'Controlled focal sweep requires multiple independent registered focus positions.')
    center=float(np.median(x))
    extent=float(np.ptp(x))
    scale=(x-center)/extent
    minimum=float(np.min(measured))
    maximum=float(np.max(measured))
    starting=[minimum*.5,maximum-minimum*.5,float(scale[np.argmax(measured)]),.3]
    issue=lambda p: p[0]+p[1]*np.exp(-.5*((scale-p[2])/p[3])**2)-measured
    result=least_squares(issue,starting,bounds=([0.,.00001,-1.0,.02],[max(maximum,.01),.9,1.0,3.0]),
                         loss='soft_l1',f_scale=.002,max_nfev=230)
    require(result.success,'Measured optical focus returns did not fit the physical focus response within originally measured limits.')
    fitted=result.x
    return float(fitted[0]),float(fitted[1]),float(fitted[2]*extent+center),float(fitted[3]*extent)


def held_original_focus_response(case,controls):
    measured=independently_observed_original_focus_sweep(case,controls)
    native=measured['optical_focus_native_mirror_observations']
    fit=[row for row in native if row['original_focus_mirror_qualified'] and row['original_physical_focus_sweep_role']=='calibrate']
    held=[row for row in native if row['original_focus_mirror_qualified'] and row['original_physical_focus_sweep_role']=='held']
    require(len(fit)>=4 and bool(held),'Retain four originally observed focus references plus a separate held optical return.')
    positions=np.array([row['independently_recorded_focus_position_mm'] for row in fit])
    reference=np.asarray([row['measured_point_amplitude'] for row in fit])
    floor,maximum,center,scale=_fit_original_mirror_focus(positions,reference)
    required=setting(controls,'maximum_independent_held_focal_relative_error',.15,.0001,.8)
    low,high=float(positions.min()),float(positions.max())
    outcomes=[]
    for row in held:
        at=row['independently_recorded_focus_position_mm']
        if low<=at<=high:
            predicted=float(floor+maximum*np.exp(-.5*((at-center)/scale)**2))
            deviation=abs(predicted-row['measured_point_amplitude'])/max(1.e-8,row['measured_point_amplitude'])
        else:
            predicted=deviation=None
        outcomes.append({'independent_held_reflector_original':row['source'],'physically_measured_focal_station_mm':at,
                         'actual_camera_focal_observed_mirror_amplitude':row['measured_point_amplitude'],'measured_optical_focal_model':predicted,
                         'original_independent_focal_model_relative_error':deviation,
                         'independently_held_focal_response_within_measured_tolerance':deviation is not None and deviation<=required})
    return {'native_actual_focal_probe_reference_sha256':measured['actual_native_lens_focus_sweep_file_sha256'],
            'actual_optimal_focus_position_estimate_mm':center,'physically_calibrated_focus_response_sigma_mm':scale,
            'native_independent_focus_fit_interval_mm':[low,high],'separately_held_original_focal_responses':outcomes}


def measured_focus_depth_stability(case,controls):
    measured=independently_observed_original_focus_sweep(case,controls)
    criteria=setting(controls,'maximum_original_focus_stage_delay_error_mm',.004,.00001,.48)
    width=setting(controls,'maximum_original_in_focus_mirror_width_mm',.011,.00005,.3)
    readable=[]
    for row in measured['optical_focus_native_mirror_observations']:
        position=row.get('actual_observed_focus_mirror_position_mm')
        observed=row.get('measured_optical_focus_point_width_mm')
        if position is None or observed is None:
            readable.append({**row,'original_camera_condition_qualifies_depth_with_focus':False})
            continue
        offset=position-row['independently_measured_optical_delay_of_reference_mm']
        stable=abs(offset)<=criteria and observed<=width
        readable.append({**row,'native_focus_position_delay_offset_mm':offset,'original_camera_condition_qualifies_depth_with_focus':stable})
    values=[row['independently_recorded_focus_position_mm'] for row in readable if row['original_camera_condition_qualifies_depth_with_focus']]
    return {'exact_original_focal_measurement_card_sha256':measured['actual_native_lens_focus_sweep_file_sha256'],
            'actual_optical_focus_camera_shift_threshold_mm':criteria,'observed_point_width_specification_mm':width,
            'originally_measured_qualified_focus_position_span_mm':[min(values),max(values)] if values else None,
            'measured_optical_focus_depth_stability_checks':readable}
