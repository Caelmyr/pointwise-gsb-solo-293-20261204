"""Use separate complex reference exposures to assess physically measured spectral phase."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .axial import point_metrics
from .reconstruction import native_depth_section,processed_spectral_data
from .schema import as_id,finite,mapping,option,ordered,require,setting,whole


@dataclass(frozen=True)
class PhaseWitness:
    station: int
    delay_mm: float
    identifier: str
    use: str
    fixture: str


def _native_phase_witnesses(case,controls):
    path=controls.get('native_reference_mirror_phase_file','calibration/independent-complex-phase-mirrors.json')
    payload=case.source.document(path)
    seen={}
    for item in ordered(payload.get('original_complex_reference_acquisitions'),'Independently acquired complex references',2,150):
        row=mapping(item,'Original reference-arm mirror position')
        station=case.station(row.get('independent_camera_Aline'))
        require(station not in seen,'Retain one physical phase standard per native A-line.')
        seen[station]=PhaseWitness(station,finite(row.get('independent_one_way_optical_delay_mm'),'Independent delay marker scale in mm',-10.,10.),
                                   as_id(row.get('original_phase_witness_id'),'Independent mirror position identity'),
                                   option(row,'phase_standard_use','fit',('fit','held')),
                                   as_id(row.get('independent_physical_reference_fixture'),'Independent axial displacement standard'))
    return list(seen.values()),path


def _valid_segment(mask):
    observed=np.flatnonzero(mask)
    if len(observed)==0:
        return observed
    blocks=np.split(observed,np.flatnonzero(np.diff(observed)>1)+1)
    return max(blocks,key=len)


def _gauge_free_phase(k,voltage,independent_position):
    center=(k[0]+k[-1])*.5
    initial=np.unwrap(np.angle(voltage*np.exp(-2j*(k-center)*independent_position)))
    return initial,float(center)


def _phase_fit_for_witness(native,item,controls):
    voltage=native.values[item.station]
    observed=native.available[item.station]
    magnitude=np.abs(voltage)
    floor=setting(controls,'physical_spectral_phase_witness_minimum_magnitude',.02,.0001,.6)
    segment=_valid_segment(observed&(magnitude>=floor))
    require(len(segment)>=40,'A physical phase witness needs forty contiguous native optical bins at useful amplitude.')
    k=native.wave_number[segment]
    phase,center=_gauge_free_phase(k,voltage[segment],item.delay_mm)
    half_width=float((k[-1]-k[0])*.5)
    x=(k-center)/half_width
    degree=whole(controls.get('native_optical_dispersion_model_degree',4),'Physical dispersion model degree',2,6)
    basis=np.polynomial.polynomial.polyvander(x,degree)
    weight=magnitude[segment]/max(np.median(magnitude[segment]),.0001)
    initial=np.linalg.lstsq(basis,phase,rcond=None)[0]
    best=least_squares(lambda p:(basis@p-phase)*weight,initial,loss='soft_l1',f_scale=.035)
    require(best.success,'Independently observed optical phase does not support this dispersion fit.')
    remainder=phase-basis@best.x
    return {'reference':item,'native_indices':segment,'x_center':center,'x_scale':half_width,
            'model':best.x,'robust_original_residual':float(np.median(np.abs(remainder))),
            'bin_coverage':float(len(segment)/len(observed)),'continuous_original_k_range':[float(k[0]),float(k[-1])]}


def independently_observed_dispersion(case,controls):
    chosen,path=_native_phase_witnesses(case,controls)
    observed=processed_spectral_data(case,{**controls,'coherent_phase_correction':'leave uncorrected'})
    require(observed.signed,'Physical phase requires the native separately measured quadrature plane.')
    rows=[]
    for item in chosen:
        fit=_phase_fit_for_witness(observed,item,controls)
        k_range=fit['continuous_original_k_range']
        parameters=fit['model']
        rows.append({'original_dispersion_Aline':item.station,'original_independent_phase_standard':item.identifier,
                     'actual_reference_fixture':item.fixture,'physical_phase_standard_use':item.use,
                     'actual_qualified_detector_bin_fraction':fit['bin_coverage'],'continuous_recorded_k_rad_mm':k_range,
                     'fitted_optical_phase_coefficient_native':parameters.tolist(),
                     'actual_linear_native_phase_delay_offset_mm':float(parameters[1]/(2*fit['x_scale'])),
                     'physical_group_delay_dispersion_proxy_mm_squared':float(parameters[2]*2/fit['x_scale']**2),
                     'median_actual_phase_radian_fit_deviation':fit['robust_original_residual']})
    return {'exact_independent_phase_witness_card_sha256':case.source.signatures[path],
            'actual_independent_spectral_dispersion_observations':rows,
            'detector_has_independently_sampled_signed_phase':True}


def _fit_baseline_phase(native,anchors,controls):
    fit_rows=[_phase_fit_for_witness(native,item,controls) for item in anchors]
    require(len(fit_rows)>=2,'A common physical dispersion correction needs at least two observed fit mirrors.')
    k=native.wave_number
    centers=[fit['continuous_original_k_range'] for fit in fit_rows]
    lo=max(edges[0] for edges in centers)
    hi=min(edges[1] for edges in centers)
    known=(k>=lo)&(k<=hi)
    require(hi-lo>.55*np.ptp(k),'Independent optical mirror fits share insufficient physical wavelength support.')
    values=[]
    for row in fit_rows:
        x=(k[known]-row['x_center'])/row['x_scale']
        phase=row['model'].copy()
        phase[:2]=0.
        values.append(np.polynomial.polynomial.polyval(x,phase))
    common=np.median(values,axis=0)
    for index,y in enumerate(values):
        y-=common
        slope=np.polynomial.polynomial.polyfit(k[known]-np.median(k[known]),y,1)
        values[index]=y-np.polynomial.polynomial.polyval(k[known]-np.median(k[known]),slope)
    spread=float(np.max(np.sqrt(np.mean(np.asarray(values)**2,axis=1))))
    result=np.zeros(k.shape)
    result[known]=common
    return result,known,spread,fit_rows


def _coherent_phase_difference(k,values,mask,target):
    source=np.flatnonzero(mask)
    if len(source)<30:
        return None
    curve=values[source]*np.exp(-2j*(k[source]-np.median(k[source]))*target)
    shape=np.unwrap(np.angle(curve))
    x=k[source]-np.mean(k[source])
    term=np.polynomial.polynomial.polyfit(x,shape,1)
    residual=shape-np.polynomial.polynomial.polyval(x,term)
    return float(np.sqrt(np.mean(residual**2))),float(term[1]*.5)


def verify_independent_phase_transfer(case,controls):
    sources,path=_native_phase_witnesses(case,controls)
    native=processed_spectral_data(case,{**controls,'coherent_phase_correction':'leave uncorrected'})
    require(native.signed,'The exact independent camera quadrature is needed for a phase removal comparison.')
    anchors=[line for line in sources if line.use=='fit']
    held=[line for line in sources if line.use=='held']
    require(bool(held),'A reference dispersion fit requires a separately observed mirror for verification.')
    phase,valid,spread,fits=_fit_baseline_phase(native,anchors,controls)
    maximum=setting(controls,'maximum_held_dispersion_phase_RMS_rad',.25,.001,5.)
    rows=[]
    for sample in held:
        line=native.values[sample.station]
        mask=valid&native.available[sample.station]
        before=_coherent_phase_difference(native.wave_number,line,mask,sample.delay_mm)
        after=_coherent_phase_difference(native.wave_number,line*np.exp(-1j*phase),mask,sample.delay_mm)
        if before is None or after is None:
            continue
        rows.append({'actual_held_optical_mirror_id':sample.identifier,'native_measured_held_camera_station':sample.station,
                     'independent_held_reflector_position_mm':sample.delay_mm,'actual_before_phase_error_RMS_rad':before[0],
                     'actual_after_phase_error_RMS_rad':after[0],'actual_after_optical_delay_offset_mm':after[1],
                     'actual_held_observation_qualified_after_using_common_phase':after[0]<=maximum})
    return {'exact_native_dispersion_source_sha256':case.source.signatures[path],'actual_independent_fitted_phase_witness_ids':[fit['reference'].identifier for fit in fits],
            'original_reflector_phase_fit_spread_RMS_rad':spread,'independent_phase_transfer_held_comparisons':rows,
            'common_measured_phase_rad_on_native_k_grid':[float(value) if known else None for value,known in zip(phase,valid)],
            'actual_transfer_supported_wavenumbers':native.wave_number[valid].tolist()}


def corrected_held_ordinary_depth_compare(case,controls):
    require(case.phase_shift is not None and case.original_quadrature is not None,
            'Choose an archive with a separately measured phase standard plus actual camera quadrature.')
    clean=native_depth_section(case,{**controls,'coherent_phase_correction':'recorded','optical_delay_visual_oversample':8})
    raw=native_depth_section(case,{**controls,'coherent_phase_correction':'leave uncorrected','optical_delay_visual_oversample':8})
    bounds=controls.get('independent_phase_held_depths_mm')
    asset=case.source.document(case.calibration_member)
    if bounds is None:
        bounds=asset.get('independent_source_translation_depths_mm')
    chosen=ordered(bounds,'Actual independent held optical depth positions',2,120)
    original_stations=asset.get('independent_translation_camera_station_indices')
    if original_stations is None:
        require(case.height==1 or len(chosen)<=case.height,'Retain an explicit original camera station for each independent optical depth standard.')
        original_stations=[0]*len(chosen) if case.height==1 else list(range(len(chosen)))
    stations=ordered(original_stations,'Independently documented original translation camera positions',len(chosen),len(chosen))
    output=[]
    for index,value in zip(stations,chosen):
        position=finite(value,'Independent held optical reflector delay in mm',-15.,15.)
        global_index=case.station(index)
        station=global_index-clean.sample_station_origin
        if station<0 or station>=len(clean.data) or not clean.support[station] or not raw.support[station]:
            output.append({'actual_held_original_Aline':index,'independent_depth_reference_mm':position,'held_depth_originally_available':False})
            continue
        correction=point_metrics(clean.axes,abs(clean.data[station]),position,.0022,.053,5.,True)
        original=point_metrics(raw.axes,abs(raw.data[station]),position,.0022,.053,5.,True)
        output.append({'actual_held_original_Aline':index,'independent_depth_reference_mm':position,
                       'held_depth_originally_available':correction['actual_center_mm'] is not None,
                       'ordinary_uncompensated_spectral_axial_point':original,'ordinary_independent_phase_corrected_spectral_axial_point':correction})
    return {'actual_optical_phase_correction_file_sha256':case.source.signatures[case.calibration_member],
            'physical_independent_paired_held_reflectors':output}
