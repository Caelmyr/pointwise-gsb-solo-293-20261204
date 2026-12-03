"""Measure resolution and depth response using independently positioned point standards."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,option,ordered,require,setting


@dataclass(frozen=True)
class Mirror:
    station: int
    identity: str
    delay: float
    known_standard: str
    purpose: str
    reflectance: float


def native_mirror_card(case,controls):
    asset=controls.get('native_axial_standard_position_card','calibration/independent-axial-standard-positions.json')
    card=case.source.document(asset)
    originals=[]
    identities=set()
    stations=set()
    for item in ordered(card.get('independently_positioned_point_reflectors'),'Independent axial point positions',2,240):
        row=mapping(item,'Original physically placed mirror')
        station=case.station(row.get('original_Aline_station'))
        code=as_id(row.get('measured_physical_mirror_id'),'Original physical mirror name')
        require(station not in stations and code not in identities,'Independent axial mirrors require unique native stations and identities.')
        stations.add(station)
        identities.add(code)
        originals.append(Mirror(
            station,code,
            finite(row.get('true_one_way_optical_delay_mm'),'Independent point optical delay',-30.,30.),
            as_id(row.get('independent_axial_stage_reference'),'Physical point position instrument'),
            option(row,'original_mirror_role','read',('fit','held','read')),
            finite(row.get('known_linear_reflected_intensity',.9),'Measured point reflected intensity',.0001,1.)))
    return originals,asset


def _half_height(side,peak,limit,rising):
    if rising:
        candidates=np.flatnonzero(side[:peak+1]<=limit)
        if not len(candidates):
            return None
        return int(candidates[-1])
    candidates=np.flatnonzero(side[peak:]<=limit)
    return int(candidates[0])+peak if len(candidates) else None


def _interpolate_crossing(x,y,start,end,floor):
    if abs(y[end]-y[start])<1.e-12:
        return float((x[start]+x[end])*.5)
    fractional=float((floor-y[start])/(y[end]-y[start]))
    return float(x[start]+fractional*(x[end]-x[start]))


def _parabolic_position(x,values,center):
    if center<1 or center+1==len(x):
        return float(x[center])
    a,b,c=map(float,values[center-1:center+2])
    convex=a+c-2*b
    shift=.5*(a-c)/convex if convex<0 else 0.
    return float(x[center]+np.clip(shift,-1.,1.)*(x[center+1]-x[center]))


def point_metrics(axis,amplitude,target,search,floor_distance,snr_required,signed):
    require(np.all(np.diff(axis)>0),'Axial observation axis is unavailable.')
    nearby=np.flatnonzero(np.abs(axis-target)<=search)
    if len(nearby)<5:
        return {'point_validation':'independent mirror falls outside the measured optical depth support','actual_center_mm':None}
    maximum=int(nearby[np.argmax(amplitude[nearby])])
    usable=(np.abs(axis-target)>=floor_distance)&(np.abs(axis)>.025)
    if signed:
        usable&=np.abs(axis+target)>=floor_distance
    local_noise=amplitude[usable]
    if len(local_noise)<8:
        return {'point_validation':'independent noise floor is outside sampled support','actual_center_mm':None}
    med=float(np.median(local_noise))
    robust=float(np.median(np.abs(local_noise-med)))*1.4826
    noise=max(robust+med,1.e-10)
    height=float(amplitude[maximum])
    ratio=height/noise
    if ratio<snr_required:
        return {'point_validation':'measured mirror intensity is below the frequency-domain noise limit',
                'actual_center_mm':None,'coherent_signal_to_noise_ratio':ratio,'measured_noise_amplitude':noise}
    threshold=med+.5*(height-med)
    left=_half_height(amplitude,maximum,threshold,True)
    right=_half_height(amplitude,maximum,threshold,False)
    if left is None or right is None or left+1>=right:
        return {'point_validation':'physical half-height crossings fall outside the sampled optical delay axis',
                'actual_center_mm':None,'coherent_signal_to_noise_ratio':ratio,'measured_noise_amplitude':noise}
    lower=_interpolate_crossing(axis,amplitude,left,left+1,threshold)
    upper=_interpolate_crossing(axis,amplitude,right-1,right,threshold)
    center=_parabolic_position(axis,amplitude,maximum)
    return {'point_validation':'observed','actual_center_mm':center,'estimated_point_amplitude':height,
            'actual_half_amplitude_crossings_mm':[lower,upper],'measured_optical_amplitude_FWHM_mm':upper-lower,
            'coherent_signal_to_noise_ratio':ratio,'measured_noise_amplitude':noise,
            'sample_interval_mm':float(axis[1]-axis[0]),'independent_nominal_point_error_mm':center-target}


def _mirror_reading(case,placement,controls):
    observed=native_depth_section(case,{**controls,'optical_delay_visual_oversample':8,'native_station_interval':[placement.station,placement.station+1]})
    record={'native_reflection_standard_station':placement.station,'physical_reflector_original_id':placement.identity,
            'known_independent_reference_delay_mm':placement.delay,'original_independent_axial_stage':placement.known_standard,
            'original_mirror_use':placement.purpose,'independently_known_linear_reflectance':placement.reflectance,
            'measured_camera_spectrum_fraction':float(observed.measured_coverage[0])}
    if not observed.support[0]:
        return {**record,'point_validation':'actual camera wavelength coverage is insufficient','actual_center_mm':None}
    if placement.delay<0 and not observed.signed_by_original_quadrature:
        return {**record,'point_validation':'negative physical depth requires independently recorded quadrature','actual_center_mm':None}
    search=setting(controls,'axial_standard_peak_search_radius_mm',.020,.001,.150)
    floor=setting(controls,'axial_standard_independent_floor_spacing_mm',.06,search+.00001,1.)
    ratio=setting(controls,'axial_standard_minimum_coherent_SNR',12.,1.,800.)
    metrics=point_metrics(observed.axes,abs(observed.data[0]),placement.delay,search,floor,ratio,observed.signed_by_original_quadrature)
    return {**record,**metrics}


def independent_axial_resolution(case,controls):
    fixtures,asset=native_mirror_card(case,controls)
    width=setting(controls,'optical_point_FWHM_tolerance_mm',.009,.0001,.5)
    offset=setting(controls,'optical_point_center_tolerance_mm',.002,.000001,.5)
    records=[]
    for item in fixtures:
        row=_mirror_reading(case,item,controls)
        if row['actual_center_mm'] is not None:
            row['measured_resolution_qualified']=row['measured_optical_amplitude_FWHM_mm']<=width and abs(row['independent_nominal_point_error_mm'])<=offset
        else:
            row['measured_resolution_qualified']=False
        records.append(row)
    return {'exact_axial_standard_card_sha256':case.source.signatures[asset],'maximum_point_response_width_mm':width,
            'maximum_measured_axial_error_mm':offset,'independent_native_point_spread_measurements':records,
            'qualified_independent_point_count':sum(row['measured_resolution_qualified'] for row in records)}


def compare_measured_spectral_windows(case,controls):
    candidates=ordered(controls.get('native_point_response_window_candidates',['rectangular','hann','tukey','blackman']),
                       'Selected optical apodization alternatives',2,4)
    fixtures,asset=native_mirror_card(case,controls)
    native_line=controls.get('axial_standard_comparison_station',fixtures[0].station)
    line=case.station(native_line)
    mirror=next((item for item in fixtures if item.station==line),None)
    require(mirror is not None,'Choose an actual independently placed point reflector by camera station.')
    rows=[]
    minimum_outside=setting(controls,'axial_comparison_sidelobe_clearance_mm',.015,.001,.2)
    for candidate in candidates:
        settings={**controls,'physical_wavenumber_window':candidate}
        record=_mirror_reading(case,mirror,settings)
        section=native_depth_section(case,{**settings,'native_station_interval':[line,line+1],'optical_delay_visual_oversample':8})
        if record['actual_center_mm'] is not None:
            peak=record['estimated_point_amplitude']
            offset=np.abs(section.axes-mirror.delay)
            selected=(offset>minimum_outside)&(offset<.08)
            obs=np.abs(section.data[0,selected])
            if len(obs):
                record['maximum_nearby_axial_sidelobe_relative_dB']=float(20*np.log10(max(1.e-12,np.max(obs)/peak)))
        rows.append({'physical_spectral_window':candidate,**record})
    return {'independent_position_original_sha256':case.source.signatures[asset],
            'native_optical_point_window_tradeoff':rows,'physical_nearby_sidelobe_exclusion_mm':minimum_outside}


def _sensitivity_fit(depth,logs,weights):
    center=float(np.mean(depth))
    shift=np.ptp(depth)
    require(shift>.05,'Fit the optical sensitivity from actual references spanning deeper and shallower optical delay.')
    x=(depth-center)/shift
    initial=np.array([np.average(logs,weights=weights),0.,0.])
    result=least_squares(lambda p:(np.polynomial.polynomial.polyval(x,p)-logs)*np.sqrt(weights),
                         initial,loss='soft_l1',f_scale=.08,max_nfev=200)
    require(result.success,'Physical calibration mirrors did not produce a supported depth sensitivity fit.')
    return result.x,center,shift


def original_depth_sensitivity(case,controls):
    source,asset=native_mirror_card(case,controls)
    measured=[_mirror_reading(case,item,controls) for item in source]
    anchors=[row for row in measured if row['original_mirror_use']=='fit' and row['actual_center_mm'] is not None]
    require(len(anchors)>=4,'At least four supported independent fit mirrors establish camera response across depth.')
    depth=np.array([row['known_independent_reference_delay_mm'] for row in anchors])
    logs=np.array([np.log(row['estimated_point_amplitude']/np.sqrt(row['independently_known_linear_reflectance'])) for row in anchors])
    strength=np.clip([row['coherent_signal_to_noise_ratio'] for row in anchors],1.,400.)
    model,center,scale=_sensitivity_fit(depth,logs,np.array(strength)/np.max(strength))
    max_deviation=setting(controls,'native_depth_sensitivity_held_limit_dB',1.15,.01,40.)
    minimum,maximum=float(depth.min()),float(depth.max())
    records=[]
    for row in measured:
        if row['actual_center_mm'] is None:
            continue
        location=row['known_independent_reference_delay_mm']
        if minimum<=location<=maximum:
            value=float(np.exp(np.polynomial.polynomial.polyval((location-center)/scale,model)))
            actual=row['estimated_point_amplitude']/np.sqrt(row['independently_known_linear_reflectance'])
            residual=float(20*np.log10(actual/value))
        else:
            value=residual=None
        records.append({**row,'physical_fitted_normalized_sensitivity':value,'observed_depth_response_deviation_dB':residual,
                        'independent_depth_response_inside_original_fit_band':value is not None,
                        'depth_sensitivity_original_accepted':residual is not None and abs(residual)<=max_deviation})
    require(any(row['original_mirror_use']=='held' for row in records),'Original depth response verification needs an actual held mirror.')
    points=np.linspace(minimum,maximum,100)
    curve=np.exp(np.polynomial.polynomial.polyval((points-center)/scale,model))
    return {'original_mirror_position_file_sha256':case.source.signatures[asset],'native_detector_depth_response_verified':records,
            'measured_optical_sensitivity_curve':[[float(x),float(y)] for x,y in zip(points,curve)],
            'actual_fitted_optical_delay_support_mm':[minimum,maximum],'maximum_physically_measured_held_response_error_dB':max_deviation}


def separated_axial_candidates(case,controls):
    index=case.station(controls.get('Aline_station',case.height//2))
    measured=native_depth_section(case,{**controls,'native_station_interval':[index,index+1],'optical_delay_visual_oversample':8})
    require(bool(measured.support[0]),'This native spectrum has insufficient actual camera support.')
    values=abs(measured.data[0])
    width=setting(controls,'independent_depth_candidates_minimum_optical_spacing_mm',.006,.0002,.2)
    floor=setting(controls,'independent_depth_candidate_prominence',.004,.00001,.5)
    selected,_=find_peaks(values,prominence=floor,distance=max(1,int(width/measured.native_dft_spacing)))
    low=setting(controls,'independent_depth_candidates_first_mm',.06,-10.,10.)
    high=setting(controls,'independent_depth_candidates_last_mm',.78,low+.001,10.)
    candidates=[]
    for location in selected:
        if low<=measured.axes[location]<=high:
            candidates.append({'physical_candidate_optical_delay_mm':_parabolic_position(measured.axes,values,location),
                               'original_coherent_difference_amplitude':float(values[location]),
                               'native_bin_index':int(location)})
    return {'original_camera_Aline_station':index,'native_axial_amplitude_candidates':candidates,
            'physically_distinguishable_axial_candidate_spacing_mm':width,'uses_actual_signed_channel':measured.signed_by_original_quadrature}
