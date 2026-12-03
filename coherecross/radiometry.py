"""Calibrate original spectral sensor words against physically separate wavelength and radiometric references."""

from dataclasses import dataclass

import numpy as np

from .archive import native_camera_plane
from .schema import as_id,finite,mapping,member_name,ordered,require,setting,whole


@dataclass(frozen=True)
class PhysicalWavenumberLine:
    code: str
    member: str
    optically_observed_native_center: float
    calibrated_k_rad_mm: float
    mode: str
    camera_error_px: float


def actual_native_detector_word(case,controls):
    row=case.station(controls.get('Aline_station',case.height//2))
    column=whole(controls.get('native_spectral_channel',case.width//2),'Original native camera wavelength pixel',0,case.width-1)
    available=bool(case.valid[row,column])
    real=int(case.original_real[row,column])
    complex_=int(case.original_quadrature[row,column]) if case.original_quadrature is not None else None
    camera=float(real)/65535.
    standard=(camera-case.dark_fraction)/case.photon_gain[column]
    actual=bool(available and camera<.999)
    return {'source_native_Aline_detector_index':row,'source_native_photometer_channel':column,'read_independent_wave_number_rad_mm':float(case.wave_number[column]),
            'wavelength_nm_from_native_k':float(2*np.pi*1e6/case.wave_number[column]),'native_unsigned_real_camera_code':real if available else None,
            'native_unsigned_quadrature_camera_code':complex_ if available else None,
            'original_calibrated_dark_and_flat_signal':float(standard) if actual else None,'actual_native_detector_reliable_support':available,
            'original_independently_measured_detector_dark_fraction':case.dark_fraction,'calibrated_native_photon_gain':float(case.photon_gain[column]),
            'native_original_detector_file_sha256':case.source.signatures[case.real_member]}


def camera_spectral_support_worksheet(case,controls):
    light=case.original_real.astype(float)/65535.
    minimum=setting(controls,'detector_quality_minimum_native_fraction',.054,.0,.7)
    max_=setting(controls,'detector_quality_maximum_native_fraction',.995,.22,1.)
    require(max_>minimum,'Choose actual increasing native spectral detector quality limits.')
    low_values=case.valid&(light<minimum)
    hot_values=case.valid&(light>=max_)
    acquire=case.valid&~(low_values|hot_values)
    output=[]
    for idx,source in enumerate(acquire):
        row=light[idx]
        seen=case.valid[idx]
        available=row[seen]
        spans=np.flatnonzero(source)
        if len(spans):
            excluded=np.split(spans,np.flatnonzero(np.diff(spans)>1)+1)
            largest=max(len(piece) for piece in excluded)
        else:
            largest=0
        output.append({'camera_Aline_original_index':idx,'raw_camera_quality_measured_bins':int(seen.sum()),
                       'native_clipped_camera_bins':int(hot_values[idx].sum()),'native_dim_original_camera_bins':int(low_values[idx].sum()),
                       'actual_longest_contiguous_usable_camera_band_bins':largest,'independently_observed_optical_channel_range_fraction':[float(available.min()),float(available.max())] if available.size else None})
    return {'actual_camera_optical_spectral_quality_levels':[minimum,max_],'native_camera_support_original_bins':int(acquire.sum()),
            'actual_detector_quality_originals_by_profile':output,'coherent_camera_native_intensity_field':light.T.tolist(),
            'measured_only_pixels':case.valid.T.tolist()}


def _raw_reference_card(case):
    card=mapping(case.source.manifest.get('physically_captured_optical_reference_card'),'Independently captured detector dark and illumination reference')
    shutter=[]
    flats=[]
    seen=set()
    for raw in ordered(card.get('separate_calibration_captures'),'Original dark and known illumination camera references',4,65):
        control=mapping(raw,'Actual optical source reference level')
        path=member_name(control.get('original_camera_asset'))
        require(path not in seen,'Each independently measured camera calibration level needs an original frame.')
        seen.add(path)
        role=control.get('purpose')
        require(role in ('dark','gain-fit','gain-return'),'Use independent physical detector dark, gain fit or holdout calibration frames.')
        image=native_camera_plane(case.source.asset(path)).astype(float)/65535.
        require(image.shape[1]==case.width,'The independent detector response reference needs the original camera spectral bins.')
        geometry=control.get('recorded_input_photon_level')
        clock=finite(control.get('original_camera_tick_msec'),'Independently measured camera calibration clock',0.,1.e10)
        if role=='dark':
            shutter.append((path,image,clock))
        else:
            brightness=finite(geometry,'Independent photometer fullfield light fraction',.001,8.)
            flats.append((path,image,brightness,role,clock))
    require(len(shutter)>=2,'An independently observed detector background needs two physically captured dark raws.')
    return card,shutter,flats


def independent_native_spectral_dark(case,controls):
    card,darks,flats=_raw_reference_card(case)
    values=np.stack([np.median(field,axis=0) for _,field,_ in darks])
    observation=np.median(values,axis=0)
    variation=1.4826*np.median(np.abs(values-observation),axis=0)
    camera=setting(controls,'maximum_dark_camera_dc_rms_fraction',.007,.00001,.30)
    rows=[]
    for (name,optical,time),signal in zip(darks,values):
        shift=signal-observation
        measured=float(np.sqrt(np.mean(shift**2)))
        rows.append({'actual_native_dark_reference_image':name,'native_detector_dark_frame_clock_ms':time,
                     'observed_camera_dark_median':float(np.median(signal)),'actual_camera_dark_diff_from_original_cohort':measured,
                     'original_native_reference_dark_stable':measured<=camera,'source_original_dark_frame_sha256':case.source.signatures[name]})
    series=[{'native_spectral_detector_pixel':index,'independently_observed_wavelength_k_rad_mm':float(case.wave_number[index]),
             'native_original_dark_optical_fraction':float(value),'physically_measured_dark_local_noise_floor':float(variation[index])}
            for index,value in enumerate(observation)]
    return {'native_independent_dark_originals':rows,'original_ambient_detector_band_values':series,'native_dark_source_error_test':camera,
            'measured_optical_dark_across_k':observation.tolist()}


def _column_gain_fit(case,controls):
    card,dark,flat=_raw_reference_card(case)
    dark_optic=np.median(np.stack([np.median(sample,axis=0) for _,sample,_ in dark]),axis=0)
    training=[entry for entry in flat if entry[3]=='gain-fit']
    hold=[entry for entry in flat if entry[3]=='gain-return']
    require(len(training)>=2 and len(hold)>=1,'Reference gain needs measured levels and at least one separate held optical exposure.')
    exposures=np.asarray([sample[2] for sample in training])
    require(np.ptp(exposures)>.015,'Actual spectral detector gain calibration needs distinctly measured light levels.')
    observed=np.stack([np.median(sample[1],axis=0) for sample in training])
    valid=(observed>.008)&(observed<.994)
    target=(observed-dark_optic)*valid
    weights=np.sum(exposures[:,None]**2*valid,axis=0)
    taps=np.divide(np.sum(exposures[:,None]*target,axis=0),weights,out=np.zeros(case.width),where=weights>0)
    floor=setting(controls,'minimum_calibrated_camera_spectral_line_gain',.05,.0001,4.)
    measured=(taps>floor)&(valid.sum(axis=0)>=2)
    return taps,measured,dark_optic,training,hold


def independent_sensor_camera_gain(case,controls):
    mean,known,dark,train,held=_column_gain_fit(case,controls)
    tolerance=setting(controls,'maximum_held_camera_gain_deviation_fraction',.023,.0001,.55)
    verification=[]
    for name,image,intensity,kind,clk in held:
        observed=np.median(image,axis=0)
        compatible=known&(observed<.994)
        effective=dark+mean*intensity
        residual=(effective-observed)[compatible]
        deviation=float(np.sqrt(np.mean(residual**2))) if residual.size else None
        verification.append({'separately_recorded_gain_return_camera_original':name,'true_retained_independent_gain_return_sha256':case.source.signatures[name],
                             'native_contact_probe_optical_clock_ms':clk,'independently_recorded_light_input':intensity,'spectral_bins_held_in_actual_check':int(compatible.sum()),
                             'physically_sampled_camera_gain_holdout_rms_fraction':deviation,'independently_verified_raw_sensor_response_qualified':deviation<=tolerance if deviation is not None else None})
    return {'original_reference_camera_training_members':[one[0] for one in train],'spectral_camera_gain_per_native_bin':mean.tolist(),
            'actually_observed_valid_camera_gain_bins':known.tolist(),'held_camera_gain_original_comparison':verification,
            'native_sensor_gain_check_cutoff_fraction':tolerance}


def _reference_peak_centroid(image,start,end):
    vals=np.median(image[:,start:end],axis=0)
    dark=float(np.percentile(vals,15))
    relative=vals-dark
    if np.ptp(relative)<.014:
        return None
    top=float(np.max(relative))
    weights=np.maximum(relative-top*.28,0.)
    found=np.flatnonzero(weights>0.)
    if len(found)<2 or found[0]==0 or found[-1]==len(vals)-1:
        return None
    col=np.arange(start,end)
    center=float(np.dot(col,weights)/np.sum(weights))
    spread=float(np.sqrt(np.dot((col-center)**2,weights)/np.sum(weights)))
    return center,spread


def _measured_wavenumber_peaks(case,controls):
    data=mapping(case.source.manifest.get('original_camera_physical_k_reference_lines'),'Independent original wavenumber spectroscopy calibration')
    actual=[]
    seen=set()
    discarded=[]
    for row in ordered(data.get('measured_original_reference_lines'),'Physically marked spectral standards',5,90):
        item=mapping(row,'One optical spectral detector calibration line')
        code=as_id(item.get('physical_wavelength_standard_id'),'Original traceable spectral line identifier')
        require(code not in seen,'Each physical original wavelength reference must appear once.')
        seen.add(code)
        source=member_name(item.get('original_native_peaks_file'))
        sensor=native_camera_plane(case.source.asset(source)).astype(float)/65535.
        require(sensor.shape[1]==case.width,'The spectral reference detector sampling must match the normal native camera width.')
        bounds=ordered(item.get('native_camera_search_columns'),'Raw detector columns of this reference',2,2)
        lo=whole(bounds[0],'Native left spectral wavelength reading column',0,case.width-4)
        hi=whole(bounds[1],'Exclusive right native wavelength column',lo+4,case.width)
        wavelength=finite(item.get('actual_measured_standard_wavelength_nm'),'Independently recorded reference spectral wavelength in nm',150.,3500.)
        mode=item.get('role','fit')
        require(mode in ('fit','independent'),'The independent wavelength reference must be fitting or held.')
        detected=_reference_peak_centroid(sensor,lo,hi)
        if detected is None:
            discarded.append(code)
            continue
        center,extent=detected
        actual.append(PhysicalWavenumberLine(code,source,center,2*np.pi*1e6/wavelength,mode,extent))
    return actual,discarded


def independently_measured_wavenumber_peaks(case,controls):
    readings,discarded=_measured_wavenumber_peaks(case,controls)
    return {'independently_sampled_actual_wavelength_lines':[
        {'physical_reference_line':line.code,'original_reference_member':line.member,
         'exact_reference_camera_original_sha256':case.source.signatures[line.member],
         'actual_native_camera_centroid_px':line.optically_observed_native_center,
         'measured_camera_line_sigma_px':line.camera_error_px,'independent_reference_wavenumber_rad_mm':line.calibrated_k_rad_mm,
         'original_reference_use':line.mode} for line in readings],
        'original_unobserved_line_ids':discarded}


def fitted_original_wavenumber_grid(case,controls):
    calibration,skipped=_measured_wavenumber_peaks(case,controls)
    fit=[row for row in calibration if row.mode=='fit']
    test=[row for row in calibration if row.mode=='independent']
    degree=whole(controls.get('native_spectral_grid_fit_degree',2),'Original spectrometer polynomial degree',1,4)
    require(len(fit)>degree+1 and len(test)>=1,'Independent camera pixel-to-k fitting needs physical calibration lines distributed amongst held lines.')
    used_x=np.array([row.optically_observed_native_center for row in fit])
    used_k=np.array([row.calibrated_k_rad_mm for row in fit])
    require(np.ptp(used_x)>.30*case.width,'The actual line readings cover insufficient spectral detector width.')
    model=np.polynomial.Polynomial.fit(used_x,used_k,degree)
    actual_bins=np.arange(case.width)
    measured=model(actual_bins)
    require(np.all(np.diff(measured)>0) or np.all(np.diff(measured)<0),'The fitted independently sampled detector wavenumbers are not monotonic.')
    minimum,maximum=float(used_x.min()),float(used_x.max())
    guard=setting(controls,'maximum_held_k_calibration_error_rad_mm',3.0,.00001,200.)
    outcome=[]
    for known in test:
        predicted=float(model(known.optically_observed_native_center))
        error=predicted-known.calibrated_k_rad_mm
        outcome.append({'held_optical_reference_line':known.code,'actual_center_native_spectral_camera_px':known.optically_observed_native_center,
                        'true_standard_wavenumber_rad_mm':known.calibrated_k_rad_mm,'fitted_camera_wavenumber_rad_mm':predicted,
                        'measured_held_camera_line_error_rad_mm':error,'whole_k_range_originally_observed_in_fitting':minimum<=known.optically_observed_native_center<=maximum,
                        'physically_held_wavenumber_calibration_qualified':abs(error)<=guard})
    return {'actual_optically_fitted_detector_polynomial_degree':degree,'native_fitting_line_original_ids':[line.code for line in fit],
            'mean_original_closest_fitted_reference_line_error_rad_mm':float(np.sqrt(np.mean((model(used_x)-used_k)**2))),
            'independent_wavelength_calibration_camera_observations':outcome,'physically_unobserved_original_wavelength_calibration_lines':skipped,
            'calibration_measured_only_native_camera_wavenumbers':[float(k) if minimum<=x<=maximum else None for x,k in zip(actual_bins,measured)],
            'original_wavenumber_calibration_native_pixels_with_actual_support_range':[minimum,maximum]}
