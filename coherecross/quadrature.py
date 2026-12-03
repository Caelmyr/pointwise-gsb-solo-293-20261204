"""Qualify independent camera quadrature channels and quantify actual axial mirror leakage."""

import numpy as np

from .archive import native_camera_plane
from .reconstruction import _resample_segment,_window,processed_spectral_data
from .schema import as_id,finite,mapping,ordered,require,setting,whole


def _phase_camera_card(case,controls):
    asset=controls.get('original_quadrature_channel_calibration_card','calibration/native-quadrature-arm-reference.json')
    card=case.source.document(asset)
    anchors=[]
    visited=set()
    for item in ordered(card.get('independently_scanned_true_quadrature_mirrors'),'Independent quadrature scan stations',2,230):
        source=mapping(item,'Original physically held quadrature mirror observation')
        station=case.station(source.get('original_Aline'))
        require(station not in visited,'The quadrature card repeats a camera station.')
        visited.add(station)
        usage=source.get('original_capture_role')
        require(usage in ('calibrate','hold'),'Original quadrature stations must declare calibration or independent hold.')
        anchors.append({'station':station,'identity':as_id(source.get('physical_quadrature_mirror_id'),'Actual quadrature setup ID'),
                        'depth':finite(source.get('independent_signed_optical_position_mm'),'Original optical stage setting in mm',-10.,10.),
                        'usage':usage})
    return anchors,asset


def _native_base_inputs(case,controls):
    native=processed_spectral_data(case,{**controls,'coherent_phase_correction':'leave uncorrected','read_independent_original_quadrature':True})
    require(native.signed,'Use a camera archive containing a separately measured native optical quadrature.')
    return native


def _phase_arm_design(k,delay):
    center=float(np.median(k))
    phase=2*(k-center)*delay
    return np.column_stack([np.ones(len(k)),np.cos(phase),np.sin(phase)])


def fit_independent_channels(native,witness,minimum):
    at=witness['station']
    available=native.available[at]
    require(available.sum()>=55,'Actual quadrature mirror does not have sufficient measured camera wavelength bins.')
    a=_phase_arm_design(native.wave_number[available],witness['depth'])
    source=native.values[at,available]
    real,_resid,*_=np.linalg.lstsq(a,source.real,rcond=None)
    imag,_resid,*_=np.linalg.lstsq(a,source.imag,rcond=None)
    real_offset=float(real[0])
    imag_offset=float(imag[0])
    channel_a=real[1:]
    channel_b=imag[1:]
    amplitude_r=np.linalg.norm(channel_a)
    amplitude_i=np.linalg.norm(channel_b)
    require(min(amplitude_r,amplitude_i)>minimum,'An originally acquired quadrature arm has insufficient fringe modulation.')
    mixing=np.vstack([channel_a,channel_b])
    determinant=float(np.linalg.det(mixing))
    require(abs(determinant)>minimum**2*.12,'Independently measured camera arms are nearly collinear.')
    angle=np.degrees(np.arctan2(determinant,float(channel_a@channel_b)))
    handedness=np.sign(determinant)
    gain=float(amplitude_i/amplitude_r)
    real_mix=float(channel_a@channel_b/amplitude_r**2)
    residual=float(np.sqrt(np.mean(np.abs((a@real+1j*(a@imag))-source)**2)))
    return {**witness,'native_gain_ratio':gain,'native_real_projection':real_mix,
            'native_observed_phase_rotation_degrees':float(angle),'independent_camera_handedness':float(handedness),
            'measured_separate_optical_channel_noise_RMS':residual,'measured_real_camera_offset':real_offset,
            'measured_imag_camera_offset':imag_offset,'measured_available_native_bin_count':int(available.sum())}


def _camera_arm_parameters(samples):
    require(bool(samples),'The actual optical camera has no usable independent quadrature fit observation.')
    sign=float(np.median([sample['independent_camera_handedness'] for sample in samples]))
    require(abs(sign)==1.,'Native quadrature reference observations disagree on physical imaging handedness.')
    observed=[row for row in samples if row['independent_camera_handedness']==sign]
    ratio=float(np.median([row['native_gain_ratio'] for row in observed]))
    projection=float(np.median([row['native_real_projection'] for row in observed]))
    gain_sq=ratio*ratio-projection*projection
    require(gain_sq>1.e-5,'Native camera reference mix has insufficient independent optical quadrature.')
    return {'imaginary_to_real_native_fringe_gain':ratio,'native_quadrature_leaks_real_component':projection,
            'actual_independent_quadrature_phase_conversion':sign*np.sqrt(gain_sq),'original_reflection_calibration_anchor_ids':[row['identity'] for row in observed]}


def _correct_channel(voltages,params):
    im=(voltages.imag-params['native_quadrature_leaks_real_component']*voltages.real)/params['actual_independent_quadrature_phase_conversion']
    return voltages.real+1j*im


def _signed_fft(native,line,values,controls):
    size=len(native.wave_number)
    uniform=np.linspace(native.wave_number[0],native.wave_number[-1],size)
    sample,present=_resample_segment(values,native.available[line],native.wave_number,uniform)
    factor=_window(native.physical_window,size,controls)
    weighted=factor*present
    require(float(weighted.sum())>1.e-4 and float(present.mean())>=.65,'Camera mirror leakage needs connected optical spectrum support.')
    spectrum=np.fft.fftshift(np.fft.fft(sample*weighted,n=8*size))/weighted.sum()
    axes=np.fft.fftshift(np.fft.fftfreq(8*size,d=uniform[1]-uniform[0]))*np.pi
    return axes,np.abs(spectrum)


def _measured_mirror_leakage(native,witness,params,controls):
    line=witness['station']
    voltages=native.values[line]
    path,raw=_signed_fft(native,line,voltages,controls)
    _,corrected=_signed_fft(native,line,_correct_channel(voltages,params),controls)
    ideal=witness['depth']
    require(abs(ideal)>=.032,'Independent camera quadrature mirror must sit away from zero optical delay.')
    radius=setting(controls,'quadrature_mirror_sign_original_search_radius_mm',.022,.002,.095)
    live=(np.abs(path-ideal)<=radius)
    mirror=(np.abs(path+ideal)<=radius)
    require(live.any() and mirror.any() and not np.any(live&mirror),'Original signed mirror windows are outside the distinct measured optical support.')
    def value(data):
        real=float(np.max(data[live]))
        ghost=float(np.max(data[mirror]))
        return real,ghost,float(20*np.log10(max(real,1.e-10)/max(ghost,1.e-10)))
    return value(raw),value(corrected)


def independently_observed_quadrature_channel_balance(case,controls):
    native=_native_base_inputs(case,controls)
    sources,path=_phase_camera_card(case,controls)
    floor=setting(controls,'minimum_native_quadrature_reference_modulation',.04,.001,.5)
    fit_samples=[]
    held_samples=[]
    for witness in sources:
        reading=fit_independent_channels(native,witness,floor)
        if witness['usage']=='calibrate':
            fit_samples.append(reading)
        else:
            held_samples.append(reading)
    require(len(fit_samples)>=2 and bool(held_samples),'Retain two independently captured quadrature mirror fits and a held mirror.')
    parameters=_camera_arm_parameters(fit_samples)
    return {'exact_original_quadrature_reference_file_sha256':case.source.signatures[path],
            'original_quadrature_camera_channel_gain_and_phase':parameters,
            'direct_native_quadrature_channel_calibrations':fit_samples,'original_held_channel_balance_observations':held_samples}


def measured_signed_mirror_suppression(case,controls):
    native=_native_base_inputs(case,controls)
    witnesses,path=_phase_camera_card(case,controls)
    params=independently_observed_quadrature_channel_balance(case,controls)['original_quadrature_camera_channel_gain_and_phase']
    threshold=setting(controls,'minimum_physically_required_anti_mirror_rejection_dB',27.,.1,85.)
    values=[]
    for item in witnesses:
        if item['usage']!='hold':
            continue
        raw,adjusted=_measured_mirror_leakage(native,item,params,controls)
        values.append({'original_held_quadrature_standard':item['identity'],'native_held_mirror_Aline':item['station'],
                       'independent_physical_signed_depth_mm':item['depth'],'native_actual_signal_to_mirrored_ghost_dB':raw[2],
                       'calibrated_actual_signal_to_mirrored_ghost_dB':adjusted[2],
                       'observed_main_fringe_amplitude_after_channel_balance':adjusted[0],
                       'actual_mirrored_fringe_after_channel_balance':adjusted[1],
                       'meets_original_conjugate_rejection_budget':adjusted[2]>=threshold})
    return {'reference_camera_phase_card_sha256':case.source.signatures[path],
            'native_quadrature_held_image_sign_rejection':values,'required_mirrored_depth_rejection_dB':threshold}


def original_phase_exposure_times(case,controls):
    asset=controls.get('independent_quadrature_exposure_clock_trace','calibration/independent-phase-exposure-clock.png')
    timestamps=case.source.document(controls.get('independent_quadrature_exposure_clock_calibration','calibration/independent-phase-exposure-clock.json'))
    values=native_camera_plane(case.source.asset(asset)).astype(float)/65535.
    duration=finite(timestamps.get('recorded_clock_microseconds_per_pixel'),'Actual camera latency recorder clock pitch',.001,100000.)
    floor=setting(controls,'exposure_clock_active_signal_fraction',.56,.02,.99)
    identity=[]
    for name,coord in mapping(timestamps.get('independent_exposure_channels'),'Original clock track sensor roles').items():
        tag=as_id(name,'Native optical exposure track role')
        track=whole(coord,'Original camera trigger raster row',0,values.shape[0]-1)
        edges=np.flatnonzero(np.diff(np.r_[False,values[track]>=floor,False]))
        spans=[]
        for one,two in edges.reshape(-1,2):
            if two-one>=2:
                spans.append({'actual_original_first_clock_column':int(one),'actual_original_stop_clock_column':int(two),
                              'actual_measured_window_start_microseconds':float(one*duration),'actual_measured_exposure_duration_microseconds':float((two-one)*duration)})
        identity.append({'physical_independent_exposure_channel':tag,'original_clock_raster_row':track,'measured_original_windows':spans})
    indexed={row['physical_independent_exposure_channel']:row['measured_original_windows'] for row in identity}
    require('real' in indexed and 'quadrature' in indexed,'The independent camera clock must have real and quadrature sensor exposure witnesses.')
    if indexed['real'] and indexed['quadrature']:
        gap=abs(indexed['real'][0]['actual_measured_window_start_microseconds']-indexed['quadrature'][0]['actual_measured_window_start_microseconds'])
    else:
        gap=None
    measured_stability=finite(timestamps.get('independently_measured_optical_state_coherence_limit_microseconds'),
                              'Physically measured setup stability time in microseconds',.001,1.e8)
    return {'native_phase_exposure_clock_source_sha256':case.source.signatures[asset],'actual_independent_optical_exposure_windows':identity,
            'original_real_quadrature_capture_skew_microseconds':gap,'independently_observed_optical_coherence_budget_microseconds':measured_stability,
            'original_phase_channels_were_captured_inside_one_optically_stable_state':gap is not None and gap<=measured_stability}
