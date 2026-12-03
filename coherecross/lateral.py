"""Assess independent lateral optical resolution targets at measured axial depth."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting


@dataclass(frozen=True)
class Target:
    label: str
    source_family: str
    first: int
    last: int
    target_delay: float
    delay_half: float
    pitch_mm: float | None
    native_edge_center_mm: float | None
    objective: str


def _lateral_targets(case,controls):
    asset=controls.get('original_lateral_resolution_calibration_card','calibration/native-optical-lateral-targets.json')
    card=case.source.document(asset)
    checked=[]
    used=set()
    for item in ordered(card.get('retained_actual_optical_lateral_test_targets'),'Physically observed native lateral optical targets',1,80):
        row=mapping(item,'Independent physical lateral knife edge or line grating')
        identity=as_id(row.get('original_physical_lateral_target_id'),'Original lateral resolution target')
        require(identity not in used,'Each physical lateral target in an optical original needs an independent identifier.')
        used.add(identity)
        group=row.get('original_physical_target_type')
        require(group in ('edge','grating'),'Optical lateral metrology supports independently marked edge and line-grating targets.')
        a,b=ordered(row.get('actual_original_camera_Aline_target_span_inclusive'),'Original measured native lateral detector station range',2,2)
        first=case.station(a)
        last=case.station(b)
        require(last-first>=8,'Retain at least nine separate native A-lines across the optically measured lateral target.')
        delay=finite(row.get('calibrated_target_one_way_optical_delay_mm'),'Actual independently measured optical depth of the lateral target',-.50,2.)
        extent=finite(row.get('original_axial_target_delay_half_width_mm'),'Independently measured optical axis target window half-width',.001,.11)
        pitch=row.get('independently_measured_lateral_line_pair_period_mm')
        location=row.get('independently_gauged_physical_edge_stage_mm')
        if group=='grating':
            pitch=finite(pitch,'Original independent physical line pair period',2*case.spacing_mm,10.)
        else:
            location=finite(location,'Independently measured actual native knife-edge stage position',first*case.spacing_mm,last*case.spacing_mm)
        name=as_id(row.get('independent_physical_lateral_optics_objective_id'),'The original actual optical probe objective or return path')
        checked.append(Target(identity,group,first,last,delay,extent,pitch,location,name))
    return checked,asset


def _native_lateral_brightness(case,target,controls):
    generated=native_depth_section(case,{**controls,'native_station_interval':[target.first,target.last+1],'optical_delay_visual_oversample':4})
    choose=np.flatnonzero((generated.axes>=target.target_delay-target.delay_half)&(generated.axes<=target.target_delay+target.delay_half))
    require(len(choose)>=5,'Retain a sufficient measured optical depth interval around the calibrated target.')
    intensity=np.max(np.abs(generated.data[:,choose]),axis=1)**2
    support=generated.support
    minimum=setting(controls,'lateral_target_minimum_original_supported_fraction',.77,.10,1.)
    require(float(np.mean(support))>=minimum,'The lateral optical target has insufficient original spectral acquisition support.')
    stations=np.arange(target.first,target.last+1)
    positions=stations*case.spacing_mm
    evidence=[{'actual_original_edge_camera_Aline':int(at),'physically_measured_stage_X_mm':float(x),
               'measured_optical_target_depth_return_intensity':float(value) if yes else None}
              for at,x,value,yes in zip(stations,positions,intensity,support)]
    return (positions[support],intensity[support]),evidence


def _knife_edge_shape(position,parameters):
    baseline,depth,center,sigma=parameters
    return baseline+depth*.5*(1.+erf((position-center)/(sigma*np.sqrt(2.))))


def _fit_lateral_edge(case,data,target):
    positions,intensity=data
    valid=len(intensity)
    group=max(3,valid//6)
    baseline=float(np.median(intensity[:group]))
    residual=float(np.median(intensity[-group:]))
    difference=residual-baseline
    require(abs(difference)>max(5.e-7,.15*float(intensity.max())),'The measured native optical edge lacked actual lateral step contrast.')
    start=[max(0.,baseline),difference,target.native_edge_center_mm,max(case.spacing_mm,np.ptp(positions)*.1)]
    maximum=max(.02,float(intensity.max())*2.)
    bounds=([0.,-maximum,float(positions.min()),case.spacing_mm*.08],[maximum,maximum,float(positions.max()),float(np.ptp(positions))])
    fit=least_squares(lambda p:_knife_edge_shape(positions,p)-intensity,start,bounds=bounds,loss='soft_l1',f_scale=max(1.e-7,abs(difference)*.02),
                      max_nfev=180)
    require(fit.success,'Actual native optical knife-edge profile does not admit a stable width observation.')
    deviations=_knife_edge_shape(positions,fit.x)-intensity
    return fit.x,float(np.sqrt(np.mean(deviations**2)))


def lateral_edge_spread_response(case,controls):
    targets,asset=_lateral_targets(case,controls)
    accepted=[item for item in targets if item.source_family=='edge']
    require(len(accepted)>0,'This original optical case does not contain an independently calibrated knife edge.')
    rows=[]
    position_error=setting(controls,'maximum_observed_independent_lateral_edge_offset_mm',.045,.001,.8)
    threshold=setting(controls,'maximum_allowed_lateral_optical_edge_20_80_width_mm',.12,.0001,2.)
    for target in accepted:
        data,real=_native_lateral_brightness(case,target,controls)
        fit,residual=_fit_lateral_edge(case,data,target)
        actual=float(fit[2])
        sigma=float(fit[3])
        edge_width=1.683242467*sigma
        mtf50=float(np.sqrt(2.*np.log(2.))/(2.*np.pi*sigma))
        error=actual-target.native_edge_center_mm
        rows.append({'physically_measured_lateral_optical_edge_target':target.label,'independently_registered_optical_objective':target.objective,
                     'independent_known_actual_lateral_edge_stage_position_mm':target.native_edge_center_mm,'observed_camera_lateral_edge_position_mm':actual,
                     'actual_lateral_edge_center_error_mm':error,'original_estimated_gaussian_20_80_edge_width_mm':edge_width,
                     'lateral_field_response_model_MTF50_cycles_per_mm':mtf50,'original_native_edge_camera_residual_RMS':residual,
                     'original_native_optical_edge_meets_specification':abs(error)<=position_error and edge_width<=threshold,
                     'native_camera_optical_edge_profile':real})
    return {'original_lateral_test_targets_reference_sha256':case.source.signatures[asset],'actual_native_fitted_optical_edge_scan_observations':rows}


def _grating_model(positions,intensity,pitch):
    origin=float(np.mean(positions))
    x=positions-origin
    cycles=np.ptp(x)/pitch
    require(cycles>=1.65,'Retain at least two physically observable grating cycles in the camera field.')
    phase=2*np.pi*x/pitch
    matrix=np.column_stack([np.ones(len(x)),x,np.cos(phase),np.sin(phase)])
    beta=np.linalg.lstsq(matrix,intensity,rcond=None)[0]
    best=least_squares(lambda p:matrix@p-intensity,beta,loss='soft_l1',f_scale=max(1.e-8,.05*float(np.ptp(intensity))))
    require(best.success,'The native optical grating does not produce a stable contrast reading at its actual measured spatial period.')
    fitted=matrix@best.x
    amplitude=float(np.linalg.norm(best.x[2:]))
    center=float(best.x[0])
    observed_contrast=amplitude/max(1.e-9,center)
    noise=float(np.sqrt(np.mean((fitted-intensity)**2)))
    return observed_contrast,noise,origin


def _native_targets_grating(case,controls):
    fields,path=_lateral_targets(case,controls)
    selected=[item for item in fields if item.source_family=='grating']
    require(len(selected)>0,'This original optical case has no independently calibrated physical grating.')
    cut=setting(controls,'minimum_original_lateral_line_pair_Michelson_contrast',.15,.001,1.)
    required_nyquist=setting(controls,'minimum_camera_samples_per_physically_observed_lateral_line_pair',2.5,2.,10.)
    rows=[]
    for item in selected:
        data,original=_native_lateral_brightness(case,item,controls)
        contrast,error,center=_grating_model(*data,item.pitch_mm)
        n=item.pitch_mm/case.spacing_mm
        rows.append({'observed_lateral_grating_target_id':item.label,'native_objective_or_probe_identity':item.objective,
                     'physically_gauged_lateral_line_pair_spacing_mm':item.pitch_mm,'lateral_original_native_target_frequency_cycles_per_mm':1./item.pitch_mm,
                     'original_native_field_contrast_measurement':contrast,'actual_native_camera_contrast_model_RMS':error,
                     'physically_calibrated_stage_origin_used_to_fit_mm':center,'actual_camera_samples_per_known_lateral_period':n,
                     'original_native_lateral_contrast_qualification':contrast>=cut and n>=required_nyquist,
                     'independent_lateral_target_camera_observation':original})
    return rows,path


def measured_lateral_line_pair_contrast(case,controls):
    rows,name=_native_targets_grating(case,controls)
    return {'physical_lateral_grating_original_target_card_sha256':case.source.signatures[name],
            'original_lateral_reflector_contrast_measurements':rows}


def compare_original_lateral_objectives(first,second,controls):
    reference,file1=_native_targets_grating(first,controls)
    measured,file2=_native_targets_grating(second,controls)
    baseline={row['observed_lateral_grating_target_id']:row for row in reference}
    common=[]
    for row in measured:
        after=row['observed_lateral_grating_target_id']
        if after not in baseline:
            continue
        old=baseline[after]
        old_period=old['physically_gauged_lateral_line_pair_spacing_mm']
        require(abs(old_period-row['physically_gauged_lateral_line_pair_spacing_mm'])<=.001*old_period,
                'Independently retain the same actual physical grating period for measured optical objective comparison.')
        previous=old['original_native_field_contrast_measurement']
        current=row['original_native_field_contrast_measurement']
        common.append({'same_lateral_original_target':after,'native_first_objective':old['native_objective_or_probe_identity'],
                       'native_second_objective':row['native_objective_or_probe_identity'],'actual_measured_lateral_contrast_change':current-previous,
                       'native_first_camera_actual_lateral_contrast':previous,'native_second_camera_actual_lateral_contrast':current,
                       'original_lateral_grating_period_mm':old_period})
    require(bool(common),'Choose separate originals with a common independently calibrated physical lateral grating.')
    return {'first_lateral_camera_target_card_sha256':first.source.signatures[file1],'second_lateral_camera_target_card_sha256':second.source.signatures[file2],
            'native_objective_lateral_comparison_on_original_targets':common}
