"""Transform actual calibrated camera wavenumbers into supported internal optical delay images."""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.signal import windows

from .schema import finite,option,ordered,require,setting,whole


@dataclass(frozen=True)
class CoherentSection:
    axes: np.ndarray
    data: np.ndarray
    support: np.ndarray
    sample_station_origin: int
    measured_coverage: np.ndarray
    signed_by_original_quadrature: bool
    physical_window: str
    native_dft_spacing: float


@dataclass(frozen=True)
class SpectralReading:
    wave_number: np.ndarray
    values: np.ndarray
    available: np.ndarray
    physical_window: str
    signed: bool
    indices: tuple
    original_phase_model_used: str


def _raw_channel(case,image,controls):
    light=np.asarray(image,dtype=float)/65535.
    low=setting(controls,'minimum_detector_safe_signal_fraction',.0,0.,.76)
    high=setting(controls,'maximum_native_spectral_intensity',.999,.23,1.)
    detector_offset=setting(controls,'original_spectrometer_dark_fraction',case.dark_fraction,0.,.65)
    reliable=(light>=low)&(light<high)&case.valid
    value=(light-detector_offset)/case.photon_gain[np.newaxis,:]
    return value,reliable


def _independent_phase_filter(case,k,controls):
    requested=option(controls,'coherent_phase_correction','recorded',('recorded','leave uncorrected','declared polynomial'))
    if requested=='recorded' and case.phase_shift is not None:
        return case.phase_shift,'actual independent spectral phase calibration'
    if requested=='declared polynomial':
        taps=ordered(controls.get('independently_measured_phase_polynomial_radians'),'Recorded phase calibration coefficients for orders zero through four',1,5)
        measured=np.asarray([finite(value,'Actual signed phase correction coefficient',-2500.,2500.) for value in taps])
        normalized=(k-np.mean(k))/max(1.,np.ptp(k)*.5)
        return np.polynomial.polynomial.polyval(normalized,measured),'physical reference phase polynomial from original controls'
    return None,'original spectral phase retained'


def _remove_camera_baseline(raw,mask,reference,controls):
    choice=option(controls,'ordinary_spectral_background','stable median',('stable median','recorded baseline','linear native fit'))
    if choice=='recorded baseline':
        require(reference is not None,'A separately observed optical center is required for this spectral background mode.')
        return raw-reference
    output=raw.copy()
    if choice=='stable median':
        for idx,row in enumerate(raw):
            known=mask[idx]
            if known.any():
                output[idx]-=np.median(row[known])
    else:
        native=np.linspace(-1.,1.,raw.shape[1])
        model=np.column_stack([native,np.ones(len(native))])
        for index,cols in enumerate(mask):
            if cols.sum()>=4:
                estimate=np.linalg.lstsq(model[cols],raw[index,cols],rcond=None)[0]
                output[index]-=model@estimate
    return output


def processed_spectral_data(case,controls):
    ordinary=option(controls,'physical_wavenumber_window','hann',('hann','rectangular','tukey','blackman'))
    low,high=0,case.width
    if 'spectrometer_native_bin_range' in controls:
        a,b=ordered(controls['spectrometer_native_bin_range'],'Independently selected original camera spectrum start and end',2,2)
        low=whole(a,'First native spectral detector column',0,case.width-64)
        high=whole(b,'Exclusive last spectral detector column',low+64,case.width)
    original,support=_raw_channel(case,case.original_real,controls)
    z=case.raw_baseline
    if case.original_quadrature is not None and controls.get('read_independent_original_quadrature',True) is True:
        quadrature,valid=_raw_channel(case,case.original_quadrature,controls)
        support&=valid
        original=_remove_camera_baseline(original,support,z,controls)+1j*_remove_camera_baseline(quadrature,support,z,controls)
        signed=True
    else:
        original=_remove_camera_baseline(original,support,z,controls)
        signed=False
    axes=case.wave_number
    coating,certainty=_independent_phase_filter(case,axes,controls)
    if coating is not None and signed:
        original*=np.exp(-1j*coating[None,:])
    if coating is not None and not signed:
        certainty='phase correction requires the independent original quadrature channel'
    order=np.argsort(axes[low:high])
    return SpectralReading(axes[low:high][order],original[:,low:high][:,order],support[:,low:high][:,order],ordinary,signed,(low,high),certainty)


def _window(kind,size,controls):
    if kind=='hann':
        return np.hanning(size)
    if kind=='tukey':
        factor=setting(controls,'tukey_native_wavenumber_taper',.24,0.,1.)
        return windows.tukey(size,alpha=factor)
    if kind=='blackman':
        return np.blackman(size)
    return np.ones(size)


def _resample_segment(row,seen,k,uniform):
    location=np.flatnonzero(seen)
    if len(location)<4:
        return np.zeros(len(uniform),dtype=row.dtype),np.zeros(len(uniform),bool)
    boundaries=np.flatnonzero(np.diff(location)>1)+1
    spans=np.split(location,boundaries)
    sampled=np.zeros(len(uniform),dtype=row.dtype)
    allowed=np.zeros(len(uniform),bool)
    for indices in spans:
        if len(indices)<4:
            continue
        start,end=k[indices[0]],k[indices[-1]]
        domain=(uniform>=start)&(uniform<=end)
        use=uniform[domain]
        valid=np.isfinite(use)
        if valid.any():
            if np.iscomplexobj(row):
                observed=PchipInterpolator(k[indices],row[indices].real)(use)+1j*PchipInterpolator(k[indices],row[indices].imag)(use)
            else:
                observed=PchipInterpolator(k[indices],row[indices])(use)
            sampled[domain]=observed
            allowed|=domain
    return sampled,allowed


def _lateral_window(case,controls):
    values=controls.get('native_station_interval',[0,case.height])
    x0,x1=ordered(values,'Independently selected A-line station interval',2,2)
    lo=whole(x0,'First native A-line camera station',0,case.height-1)
    hi=whole(x1,'Last exclusive native A-line station',lo+1,case.height)
    return lo,hi


def native_depth_section(case,controls):
    source=processed_spectral_data(case,controls)
    lo,hi=_lateral_window(case,controls)
    step=whole(controls.get('optical_delay_visual_oversample',2),'Numerical optical delay interpolation factor',1,8)
    cap=len(source.wave_number)*step
    require((hi-lo)*cap<=8_000_000,'Use a narrower native A-line field or fewer measured wavelength bins for this section.',413)
    uniform=np.linspace(source.wave_number[0],source.wave_number[-1],len(source.wave_number))
    physics=float(uniform[1]-uniform[0])
    minimum=setting(controls,'minimum_separately_observed_spectral_fraction',.74,.08,1.)
    window=_window(source.physical_window,len(uniform),controls)
    samples=[]
    support=[]
    which=[]
    frequencies=np.fft.fftfreq(cap,d=physics)*np.pi if source.signed else np.fft.rfftfreq(cap,d=physics)*np.pi
    resolution=float(np.ptp(frequencies)/(len(frequencies)-1))
    shift_order=np.argsort(frequencies)
    for row,valid in zip(source.values[lo:hi],source.available[lo:hi]):
        values,selected=_resample_segment(row,valid,source.wave_number,uniform)
        native_coverage=float(np.mean(selected))
        good=native_coverage>=minimum and float((window*selected).sum())>1.e-7
        if good:
            windowed=values*window*selected
            bands=np.fft.fft(windowed,n=cap) if source.signed else np.fft.rfft(windowed,n=cap)
            result=bands/max(float((window*selected).sum()),1e-7)
        else:
            result=np.zeros(len(frequencies),dtype=complex)
        samples.append(result[shift_order])
        support.append(good)
        which.append(native_coverage)
    return CoherentSection(frequencies[shift_order],np.asarray(samples),np.asarray(support,dtype=bool),lo,
                           np.asarray(which),source.signed,source.physical_window,resolution)


def spectral_section_display(case,controls):
    observed=native_depth_section(case,controls)
    original=observed.axes
    minimum=setting(controls,'display_first_native_optical_delay_mm',-.05 if observed.signed_by_original_quadrature else .02,-100.,100.)
    maximum=setting(controls,'display_last_native_optical_delay_mm',.83,minimum+.00001,100.)
    keep=(original>=minimum)&(original<=maximum)
    require(keep.any(),'Choose an optical delay display inside the physically sampled transform view.')
    coefficient=observed.data[:,keep].T
    layer=np.abs(coefficient)
    balance=np.broadcast_to(observed.support,layer.shape)
    return {'sampled_one_way_optical_delay_axis_mm':original[keep].tolist(),'first_original_Aline_index':observed.sample_station_origin,
            'native_physical_Aline_pitch_mm':case.spacing_mm,'measured_native_section_camera_delay_amplitude':layer.tolist(),
            'measured_only_pixels':balance.tolist(),'original_AC_data_coverage_by_Aline':observed.measured_coverage.tolist(),
            'actual_signed_depth_support_from_quadrature':observed.signed_by_original_quadrature,
            'used_k_window_kind':observed.physical_window,'numerical_depth_sampling_spacing_mm':observed.native_dft_spacing,
            'originally_admitted_Aline_sources':int(observed.support.sum())}


def spectral_Aline(case,controls):
    picked=case.station(controls.get('Aline_station',case.height//2))
    received=native_depth_section(case,{**controls,'native_station_interval':[picked,picked+1]})
    output=[]
    for index,(depth,complex_values) in enumerate(zip(received.axes,received.data[0])):
        if index%max(1,len(received.axes)//1400):
            continue
        output.append({'optical_path_delay_mm':float(depth),'native_amplitude':float(abs(complex_values)) if received.support[0] else None,
                       'optical_phase_rad':float(np.angle(complex_values)) if received.support[0] else None})
    return {'native_camera_Aline_station':picked,'native_detector_spectral_support_fraction':float(received.measured_coverage[0]),
            'completely_available_optical_voltage_delay':bool(received.support[0]),'actual_signed_axial_side_supported':received.signed_by_original_quadrature,
            'sampled_native_delay_profile':output}


def _candidate_interval(axis,signal,controls):
    limits=controls.get('independently_selected_optical_layer_windows_mm',[[.14,.25],[.48,.74]])
    options=ordered(limits,'Physically nominated optical interface windows',2,2)
    output=[]
    for location,region in enumerate(options):
        interval=ordered(region,'One actually observed optical interface delay window',2,2)
        first=finite(interval[0],'Physical delay window start',-100.,100.)
        last=finite(interval[1],'Physical delay window end',first+.0000001,100.)
        points=np.flatnonzero((axis>=first)&(axis<=last))
        require(len(points)>=2,'An originally sampled optical depth window must include several transform bins.')
        peak=int(points[np.argmax(np.abs(signal[points]))])
        output.append((float(axis[peak]),first,last,float(abs(signal[peak]))))
    require(output[0][2]<output[1][1],'Use two non-overlapping actual optical depth regions for separated material faces.')
    return output


def fit_layer_delays(case,index,controls):
    station=case.station(index)
    accepted=native_depth_section(case,{**controls,'native_station_interval':[station,station+1],'optical_delay_visual_oversample':8})
    spectro=processed_spectral_data(case,controls)
    valid=spectro.available[station]
    if not accepted.support[0]:
        return {'actual_native_camera_station':station,'original_optical_reflection_qualified':False,'native_bins_effectively_measured':int(valid.sum()),
                'first_optical_delay_layer_mm':None,'second_optical_delay_layer_mm':None,'actual_optical_layer_interval_mm':None,
                'measured_detector_coverage_fraction':float(accepted.measured_coverage[0])}
    peaks=_candidate_interval(accepted.axes,accepted.data[0],controls)
    minimum=setting(controls,'minimum_native_reflector_magnitude',.006,.00001,.5)
    if min(item[3] for item in peaks)<minimum:
        return {'actual_native_camera_station':station,'original_optical_reflection_qualified':False,
                'native_bins_effectively_measured':int(valid.sum()),'first_optical_delay_layer_mm':None,'second_optical_delay_layer_mm':None,
                'actual_optical_layer_interval_mm':None,'measured_detector_coverage_fraction':float(accepted.measured_coverage[0]),
                'condition':'lack of sufficient actually observed native layer intensity'}
    k=spectro.wave_number[valid]
    relative=k-np.mean(k)
    source=spectro.values[station,valid]
    refine=setting(controls,'physical_layer_search_recenter_mm',.003,.0001,.08)
    if spectro.signed:
        def design(p):
            return np.column_stack([np.ones(len(k)),np.exp(2j*relative*p[0]),np.exp(2j*relative*p[1])])
    else:
        def design(p):
            a=2*relative*p[0];b=2*relative*p[1]
            return np.column_stack([np.ones(len(k)),np.cos(a),np.sin(a),np.cos(b),np.sin(b)])
    def residual(proposed):
        columns=design(proposed)
        fit=np.linalg.lstsq(columns,source,rcond=None)[0]
        values=columns@fit-source
        return np.r_[values.real,values.imag] if spectro.signed else values
    start=np.asarray([row[0] for row in peaks])
    lower=np.maximum(start-refine,[item[1] for item in peaks])
    upper=np.minimum(start+refine,[item[2] for item in peaks])
    result=least_squares(residual,np.clip(start,lower,upper),bounds=(lower,upper),loss='linear',max_nfev=95)
    require(result.success,'Measured native spectral features are inconsistent with this two-interface ordinary optical refinement.')
    first,second=map(float,result.x)
    return {'actual_native_camera_station':station,'original_optical_reflection_qualified':True,'first_optical_delay_layer_mm':first,
            'second_optical_delay_layer_mm':second,'actual_optical_layer_interval_mm':second-first,
            'measured_detector_coverage_fraction':float(accepted.measured_coverage[0]),'native_bins_effectively_measured':int(valid.sum()),
            'measured_optical_two_reflector_residual_rms':float(np.sqrt(np.mean(result.fun**2))),'original_plane_has_signed_quadrature':spectro.signed}


def measured_named_layer_delays(case,controls):
    sites=case.sites()
    if not sites:
        sites={'manual':case.station(controls.get('Aline_station',case.height//2))}
    evidence=[]
    for label,index in sites.items():
        data=fit_layer_delays(case,index,controls)
        evidence.append({'physical_material_station':label,**data})
    return {'measured_native_camera_layer_delay_sites':evidence,'purely_measured_optical_delay_scale':'one-way optical path distance in mm',
            'native_optical_detector_source_sha256':case.source.archive_sha}
