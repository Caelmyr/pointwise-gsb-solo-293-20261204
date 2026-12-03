"""Validate physical step references, uncertainties and between-session axial metrology."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .axial import _mirror_reading,native_mirror_card
from .reconstruction import fit_layer_delays
from .schema import as_id,finite,mapping,option,ordered,require,setting


@dataclass(frozen=True)
class Gauge:
    name: str
    station: int
    nominal: float
    error: float
    mode: str
    pair: tuple


def dimensional_standard_witnesses(case,controls):
    name=controls.get('actual_native_optical_step_reference_card','calibration/actual-native-step-reference.json')
    raw=case.source.document(name)
    pieces=[]
    for values in ordered(raw.get('independently_calibrated_optical_step_samples'),'Independently gauged optical step material',3,180):
        edit=mapping(values,'Independent inert step height standard')
        identity=as_id(edit.get('original_material_reference_id'),'Physical independently gauged inert step reference')
        station=case.station(edit.get('reference_original_camera_Aline'))
        nominal=finite(edit.get('independently_measured_one_way_optical_gap_mm'),'Independent optical material calibration step',.002,10.)
        error=finite(edit.get('independent_reference_optical_absolute_error_mm'),'Original traceable optical stage step error',0.,.2*nominal)
        mode=option(edit,'original_standard_use','fit',('fit','held','quick'))
        require(identity not in {label.name for label in pieces},'Each authentic optical step reference must have a distinct identity.')
        first,second=ordered(edit.get('native_observed_mirror_depth_windows_mm'),'Actual visually selected optical reflector windows',2,2)
        intervals=[]
        ends=-11.
        for region in (first,second):
            a,b=ordered(region,'Optical reflector coverage window',2,2)
            lo=finite(a,'First captured optical layer interval endpoint',-10.,10.)
            hi=finite(b,'Last captured optical layer interval endpoint',lo+.000001,10.)
            require(lo>ends,'Two measured step reference reflector windows must be disjoint and increasing.')
            ends=hi
            intervals.append((lo,hi))
        pieces.append(Gauge(identity,station,nominal,error,mode,tuple(intervals)))
    return pieces,name


def _observed_step(case,row,controls):
    windows=[list(item) for item in row.pair]
    result=fit_layer_delays(case,row.station,{**controls,'independently_selected_optical_layer_windows_mm':windows})
    observed=result['actual_optical_layer_interval_mm']
    first=result['first_optical_delay_layer_mm']
    last=result['second_optical_delay_layer_mm']
    return {'native_independently_gauged_optical_step_id':row.name,'measured_optical_step_original_station':row.station,
            'original_reference_use':row.mode,'observed_physical_optical_step_reference_mm':row.nominal,
            'independent_physical_optical_step_error_mm':row.error,'first_original_interface_optical_delay_mm':first,
            'second_original_interface_optical_delay_mm':last,'observed_detector_optical_step_gap_mm':observed,
            'original_observed_optical_step_scale_error_mm':observed-row.nominal if observed is not None else None,
            'physically_qualified_original_optical_step_return':result['original_optical_reflection_qualified']}


def measured_dimensional_step_standard(case,controls):
    witnesses,asset=dimensional_standard_witnesses(case,controls)
    source=[]
    allowed=setting(controls,'native_physical_step_standard_maximum_deviation_mm',.002,.00001,.5)
    for item in witnesses:
        measured=_observed_step(case,item,controls)
        if measured['physically_qualified_original_optical_step_return']:
            uncertainty=item.error
            discrepancy=measured['original_observed_optical_step_scale_error_mm']
            if abs(discrepancy)+uncertainty<=allowed:
                verdict='entire independent optical step comparison within specified budget'
            elif max(0.,abs(discrepancy)-uncertainty)>allowed:
                verdict='entire independent optical step comparison exceeds specified budget'
            else:
                verdict='independent optical reference error spans specified budget'
        else:
            verdict='actual camera optical interfaces were not adequately observed'
        source.append({**measured,'original_physical_step_reference_acceptance':verdict})
    return {'native_step_witness_card_exact_sha256':case.source.signatures[asset],'physical_step_standard_qualified_residual_mm':allowed,
            'actual_native_optical_step_measurement_observations':source}


def _reference_calibration_fit(widths,known,errors):
    delta=float(np.ptp(widths))
    require(delta>.035,'Physical axial scale fitting needs several different optical step heights.')
    central=float(np.median(widths))
    reading=(widths-central)/delta
    design=np.column_stack([np.ones(len(widths)),reading])
    weights=1/np.maximum(errors,.00005)
    normalized=weights/np.mean(weights)
    guess=np.linalg.lstsq(design,known,rcond=None)[0]
    fit=least_squares(lambda candidate:(design@candidate-known)*normalized,guess,loss='soft_l1',f_scale=.0009,max_nfev=150)
    require(fit.success and fit.x[1]>0.,'The independent physical standards do not produce a stable positive optical distance scale.')
    dot=fit.x[1]/delta
    offset=fit.x[0]-dot*central
    return float(dot),float(offset),float(np.sqrt(np.mean((design@fit.x-known)**2)))


def verify_native_axial_scale(case,controls):
    result=measured_dimensional_step_standard(case,controls)
    originals=result['actual_native_optical_step_measurement_observations']
    usable=[row for row in originals if row['physically_qualified_original_optical_step_return']]
    prepared=[row for row in usable if row['original_reference_use']=='fit']
    held=[row for row in usable if row['original_reference_use']=='held']
    require(len(prepared)>=3 and bool(held),'Calibrate optical distance on at least three actual fit originals and verify on a separate held original.')
    acquired=np.asarray([row['observed_detector_optical_step_gap_mm'] for row in prepared])
    reference=np.asarray([row['observed_physical_optical_step_reference_mm'] for row in prepared])
    budget=np.asarray([row['independent_physical_optical_step_error_mm'] for row in prepared])
    coefficient,intercept,scatter=_reference_calibration_fit(acquired,reference,budget)
    lower,upper=float(acquired.min()),float(acquired.max())
    maximum_error=setting(controls,'maximum_held_native_axial_scale_absolute_error_mm',.0025,.00001,.2)
    readings=[]
    for row in held:
        value=row['observed_detector_optical_step_gap_mm']
        target=coefficient*value+intercept
        error=target-row['observed_physical_optical_step_reference_mm']
        budget=row['independent_physical_optical_step_error_mm']
        readings.append({'actual_held_optical_step_reference':row['native_independently_gauged_optical_step_id'],
                         'calibrated_independently_held_optical_step_mm':target,'held_actual_camera_gap_before_calibration_mm':value,
                         'independent_step_calibration_worst_observed_error_mm':abs(error)+budget,
                         'within_native_calibrated_original_optical_step_range':lower<=value<=upper,
                         'original_step_scale_held_pass':lower<=value<=upper and abs(error)+budget<=maximum_error})
    return {'original_native_step_scale_calibration_card_sha256':result['native_step_witness_card_exact_sha256'],
            'physically_measured_optical_stage_scale_gain':coefficient,'physically_measured_optical_stage_scale_offset_mm':intercept,
            'actual_original_optical_step_scale_reference_RMS_mm':scatter,'optical_step_camera_original_fit_interval_mm':[lower,upper],
            'independently_observed_native_optical_scale_held_points':readings}


def _original_mirror_station_links(first,second,controls):
    a,afile=native_mirror_card(first,controls)
    b,bfile=native_mirror_card(second,controls)
    a_by_id={item.identity:item for item in a}
    b_by_id={item.identity:item for item in b}
    requested=controls.get('actual_same_native_mirror_references',sorted(a_by_id.keys()&b_by_id.keys()))
    chosen=[as_id(item,'Independent actual mirror reference identity') for item in ordered(requested,'Original independent matched mirrors',2,160)]
    require(len(chosen)==len(set(chosen)) and set(chosen)<=a_by_id.keys()&b_by_id.keys(),'Each physical mirror comparison needs two documented actual reference positions.')
    return [(a_by_id[name],b_by_id[name]) for name in chosen],afile,bfile


def compare_reference_mirror_axial_response(first,second,controls):
    pairs,afile,bfile=_original_mirror_station_links(first,second,controls)
    pair_error=setting(controls,'maximum_allowed_same_mirror_independent_stage_discrepancy_mm',.001,.00001,.2)
    max_width_delta=setting(controls,'maximum_same_standard_axial_resolution_change_mm',.002,.00001,2.)
    observations=[]
    for one,two in pairs:
        require(abs(one.delay-two.delay)<=pair_error and one.known_standard==two.known_standard,
                'Repeat optical acquisition requires the same independently recorded physical mirror stage and nominal position.')
        a=_mirror_reading(first,one,controls)
        b=_mirror_reading(second,two,controls)
        core={'mirrored_actual_physical_standard_id':one.identity,
              'first_original_optical_Aline':one.station,'second_original_optical_Aline':two.station,
              'first_observed_mirror_result':a,'second_observed_mirror_result':b}
        if a['actual_center_mm'] is None or b['actual_center_mm'] is None:
            observations.append({**core,'actual_optical_depth_position_change_mm':None,'native_point_width_change_mm':None})
            continue
        movement=b['actual_center_mm']-a['actual_center_mm']
        resolution=b['measured_optical_amplitude_FWHM_mm']-a['measured_optical_amplitude_FWHM_mm']
        observations.append({**core,'actual_optical_depth_position_change_mm':movement,
                             'native_point_width_change_mm':resolution,'same_reference_axial_response_stable':abs(resolution)<=max_width_delta})
    return {'first_original_mirror_reference_card_sha256':first.source.signatures[afile],
            'second_original_mirror_reference_card_sha256':second.source.signatures[bfile],
            'native_independently_repeated_optical_reference_comparisons':observations}
