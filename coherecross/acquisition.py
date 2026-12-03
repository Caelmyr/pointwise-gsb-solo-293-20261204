"""Operate independently timed spectral line groups and validate stationary camera references."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares

from .archive import native_camera_plane
from .axial import point_metrics
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,member_name,ordered,require,setting,whole


@dataclass(frozen=True)
class ClockedLine:
    identity: str
    station: int
    clock_ms: float
    actual_stage_mm: float
    witness: int
    role: str


def originally_clocked_camera_lines(case,controls):
    asset=controls.get('coherence_camera_clock_delivery_card','calibration/independent-section-camera-timing.json')
    record=case.source.document(asset)
    sensor=mapping(record.get('stage_encoder_camera_calibration'),'Native independent stage readout calibration')
    captured=member_name(sensor.get('original_camera_encoder_monitor_member'))
    frame=native_camera_plane(case.source.asset(captured))
    pitch=finite(sensor.get('independently_calibrated_stage_scale_mm_per_column'),'Independent encoder stage scale per native camera column',1.e-6,20.)
    origin=finite(sensor.get('independently_measured_native_encoder_stage_zero_mm'),'Measured physical encoder zero point',-500.,500.)
    base=finite(sensor.get('independent_original_clock_zero_ms'),'Independent timing monitor zero',0.,1.e9)
    ratio=finite(sensor.get('actual_monitor_recording_ms_per_raw_column'),'Observed native timing raster pitch in milliseconds',.00001,200.)
    tolerance=setting(controls,'maximum_documented_exposure_clock_registration_error_ms',.21,.000001,50.)
    rows=[]
    used=set()
    for value in ordered(record.get('actual_camera_line_readouts'),'Original physically captured timestamp records',3,300):
        row=mapping(value,'Original exposure readout and separate stage encoder member')
        identifier=as_id(row.get('actual_camera_exposure_key'),'Original clocked detector line')
        station=case.station(row.get('original_optical_Aline_station'))
        require(identifier not in used,'Original camera clock records must have unique exposure identities.')
        used.add(identifier)
        clock=finite(row.get('original_sensor_reported_exposure_clock_ms'),'Observed actual camera exposure time',0.,1.e9)
        x=whole(row.get('original_independent_encoder_camera_column'),'Original observed encoder track position column',0,frame.shape[1]-1)
        y=whole(row.get('native_independent_encoder_monitor_exposure_row'),'The retained independent clock detector row',0,frame.shape[0]-1)
        signal=frame[y]
        signal_floor=setting(controls,'minimum_actual_encoder_phase_strip_fraction',.57,.001,.96)*65535.
        observed=np.flatnonzero(signal>signal_floor)
        if len(observed)<2 or x not in observed:
            continue
        contiguous=np.split(observed,np.flatnonzero(np.diff(observed)>1)+1)
        support=next((bar for bar in contiguous if x in bar),None)
        if support is None or len(support)>16:
            continue
        weights=signal[support].astype(float)-signal_floor
        actual=float(np.average(support,weights=weights))
        stage=origin+pitch*actual
        original_tick=whole(row.get('original_clock_monitor_time_column'),'Original independent time track marker column',0,100000)
        monitor_time=base+ratio*original_tick
        if abs(monitor_time-clock)>tolerance:
            continue
        mode=row.get('purpose')
        require(mode in ('fit','held','scan'),'Record the actual comparison role for each line.')
        rows.append(ClockedLine(identifier,station,monitor_time,stage,y,mode))
    rows.sort(key=lambda value:value.clock_ms)
    require(len(rows)>=3,'Too few actual camera exposures agree with native timing and stage witnesses.')
    require(all(right.clock_ms>left.clock_ms for left,right in pairwise(rows)),'Original clock records do not separate distinct camera exposures.')
    return rows,asset,captured


def stage_encoder_receipt(case,controls):
    originals,asset,encoder=originally_clocked_camera_lines(case,controls)
    periods=[]
    for one,two in pairwise(originals):
        dt=two.clock_ms-one.clock_ms
        periods.append({'native_first_exposure':one.identity,'native_following_exposure':two.identity,'actual_original_static_elapsed_ms':dt,
                        'measured_stage_displacement_mm':two.actual_stage_mm-one.actual_stage_mm,
                        'measured_camera_stage_mm_per_s':(two.actual_stage_mm-one.actual_stage_mm)*1000./dt})
    timeline=[{'original_camera_exposure':sample.identity,'observed_native_Aline':sample.station,'independently_measured_optical_camera_clock_ms':sample.clock_ms,
               'native_physically_observed_stage_position_mm':sample.actual_stage_mm,'native_original_encoder_track_row':sample.witness,
               'actual_stage_original_validation_role':sample.role} for sample in originals]
    return {'original_detector_clock_card_sha256':case.source.signatures[asset],'original_independent_encoder_camera_sha256':case.source.signatures[encoder],
            'actual_gauge_camera_timeline':timeline,'physical_original_camera_intervals':periods}


def _read_depth_at_time(case,settings,item,nominal):
    observed=native_depth_section(case,{**settings,'optical_delay_visual_oversample':8,'native_station_interval':[item.station,item.station+1]})
    if not observed.support[0]:
        return {'original_coherent_camera_reflector_delay_mm':None,'actual_point_read_qualifies':False}
    tolerance=setting(settings,'physical_timed_axial_standard_search_radius_mm',.032,.003,.15)
    metrics=point_metrics(observed.axes,abs(observed.data[0]),nominal,tolerance,max(.07,tolerance*2),9.,observed.signed_by_original_quadrature)
    return {'original_coherent_camera_reflector_delay_mm':metrics['actual_center_mm'],
            'original_coherent_camera_reflector_SNR':metrics.get('coherent_signal_to_noise_ratio'),
            'actual_point_read_qualifies':metrics['actual_center_mm'] is not None}


def time_series_optical_stationarity(case,controls):
    originals,asset,encoder=originally_clocked_camera_lines(case,controls)
    origin=setting(controls,'independent_timed_reference_delay_mm',.193,-5.,5.)
    movement=setting(controls,'maximum_allowed_time_series_optical_drift_mm',.009,.0001,.5)
    rows=[]
    for item in originals:
        measured=_read_depth_at_time(case,controls,item,origin)
        rows.append({'physical_clocked_Aline':item.station,'independent_clock_and_stage_capture':item.identity,'actual_scan_timing_ms':item.clock_ms,
                     'native_registered_current_stage_mm':item.actual_stage_mm,'original_monitor_capture_usage':item.role,**measured})
    valid=[row for row in rows if row['actual_point_read_qualifies']]
    if len(valid)<3:
        return {'actual_original_optical_time_observations':rows,'physical_optical_camera_clock_reference_sha256':case.source.signatures[asset],
                'optical_original_drift_stationarity':'insufficient original reflector support'}
    delay=np.asarray([row['original_coherent_camera_reflector_delay_mm'] for row in valid])
    span=float(np.ptp(delay))
    return {'actual_original_optical_time_observations':rows,'physical_optical_camera_clock_reference_sha256':case.source.signatures[asset],
            'native_independent_optical_encoder_camera_sha256':case.source.signatures[encoder],
            'observed_independent_optical_depth_range_mm':span,'allowed_actual_drift_mm':movement,
            'optical_original_drift_stationarity':'measured stable' if span<=movement else 'measured unstable'}


def _physical_scale_fit(time,values):
    shift=float(np.mean(time))
    seconds=(time-shift)/1000.
    width=float(np.ptp(seconds))
    require(width>.00001,'Select separately timed optical observations spanning physical movement.')
    basis=np.column_stack([np.ones(len(seconds)),seconds])
    guess=np.linalg.lstsq(basis,values,rcond=None)[0]
    outcome=least_squares(lambda p:basis@p-values,guess,loss='soft_l1',f_scale=.006,max_nfev=150)
    require(outcome.success,'The actual timed optical receiver did not admit a stable stage motion model.')
    return shift,np.asarray(outcome.x)


def held_axial_motion_calibration(case,controls):
    assembled=time_series_optical_stationarity(case,controls)
    data=assembled['actual_original_optical_time_observations']
    ready=[row for row in data if row['actual_point_read_qualifies']]
    fit=[row for row in ready if row['original_monitor_capture_usage']=='fit']
    held=[row for row in ready if row['original_monitor_capture_usage']=='held']
    require(len(fit)>=3 and bool(held),'Motion compensation requires independent fit and held scanner times with visible optical reference.')
    clock=np.asarray([row['actual_scan_timing_ms'] for row in fit])
    depth=np.asarray([row['original_coherent_camera_reflector_delay_mm'] for row in fit])
    center,parameters=_physical_scale_fit(clock,depth)
    tolerance=setting(controls,'physically_held_optical_motion_calibration_tolerance_mm',.002,.00001,.25)
    minimum,maximum=float(clock.min()),float(clock.max())
    checked=[]
    for sample in held:
        timing=sample['actual_scan_timing_ms']
        measured=sample['original_coherent_camera_reflector_delay_mm']
        if not minimum<=timing<=maximum:
            checked.append({**sample,'native_reference_motion_observed_error_mm':None,'original_held_camera_bracket_status':'outside original measured fit interval'})
            continue
        value=float(parameters[0]+parameters[1]*(timing-center)/1000.)
        error=measured-value
        checked.append({**sample,'native_recorded_reference_optical_prediction':value,'native_reference_motion_observed_error_mm':error,
                        'native_time_calibrated_original_within_measured_tolerance':abs(error)<=tolerance,
                        'original_held_camera_bracket_status':'within original measured timing interval'})
    return {'actual_original_time_standard_sha256':assembled['physical_optical_camera_clock_reference_sha256'],
            'independently_fitted_observed_optical_motion_mm_per_s':float(parameters[1]),'original_fit_interpolation_interval_ms':[minimum,maximum],
            'actual_time_motion_fit_reference_optical_depth_mm':float(parameters[0]),'independently_measured_fit_center_ms':center,
            'original_timed_holdout_axial_witnesses':checked}
