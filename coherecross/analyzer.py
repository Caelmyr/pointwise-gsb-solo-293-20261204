"""Check coherent polarization analyzer transfer on independently oriented passive standards."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .polarization import _separate_field_components,detector_polarization_axes
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting


@dataclass(frozen=True)
class AnalyzerSite:
    original: str
    station: int
    angle: float
    depth: float
    phase: float
    role: str


def _independent_analyzer_transfer_card(case,controls):
    name=controls.get('original_analyzer_independent_polarization_standards','calibration/native-polarization-analyzer-standards.json')
    data=case.source.document(name)
    originals=[]
    seen=set()
    for item in ordered(data.get('actual_independent_controlled_analyzer_exposures'),'Native separately characterized analyzer reference captures',4,115):
        row=mapping(item,'Independent passive azimuth and phase reference original')
        identity=as_id(row.get('original_independent_physical_azimuth_id'),'Actually measured independent polarization calibration site')
        station=case.station(row.get('original_native_camera_station'))
        require(station not in seen,'Each physically separate analyzer reference must have a distinct original camera station.')
        seen.add(station)
        state=finite(row.get('actual_independent_optical_linear_azimuth_degrees'),'Independent optically gauged input polarization azimuth',-180.,180.)
        depth=finite(row.get('independently_observed_reference_optical_depth_mm'),'Original actual optical depth of the polarization standard',-4.,4.)
        retardance=finite(row.get('original_independent_physical_retardance_rad'),'Independently observed original polarization retardance',-9.,9.)
        use=row.get('native_analyzer_standard_role')
        require(use in ('fit','held','blank'),'Retain the independent polarization standard calibration roles.')
        originals.append(AnalyzerSite(identity,station,state,depth,retardance,use))
    return originals,name


def _native_component_reading(first,second,site,controls,channels,shift):
    width=setting(controls,'independently_known_analyzer_target_depth_search_mm',.010,.001,.04)
    mask=(np.abs(first.axes-site.depth)<=width)
    if not bool(first.support[site.station]) or not bool(second.support[site.station]) or int(mask.sum())<4:
        return None
    combined=abs(first.data[site.station])**2+abs(second.data[site.station])**2
    target=np.flatnonzero(mask)
    pick=int(target[np.argmax(combined[target])])
    if combined[pick]<.000001:
        return None
    left,right=_separate_field_components(first.data[site.station,pick],second.data[site.station,pick],
                                          channels[0]['field_gain'],channels[1]['field_gain'],shift)
    return np.asarray([left,right]),float(first.axes[pick])


def _read_analyzer_transfer_positions(case,controls):
    records,asset=_independent_analyzer_transfer_card(case,controls)
    polar,phase,card=detector_polarization_axes(case,controls)
    signed={**controls,'read_independent_original_quadrature':True,'optical_delay_visual_oversample':8}
    signed.pop('native_station_interval',None)
    a=native_depth_section(polar[0]['record'],signed)
    b=native_depth_section(polar[1]['record'],signed)
    require(a.signed_by_original_quadrature and b.signed_by_original_quadrature and np.array_equal(a.axes,b.axes),
            'Separate native camera analyzer channels need the same actually supported optical delay samples.')
    values=[]
    for item in records:
        returned=_native_component_reading(a,b,item,controls,polar,phase)
        if returned is not None:
            field,axial=returned
            values.append((item,field,axial))
    return values,asset,card


def _native_known_polarization(site):
    angle=np.deg2rad(site.angle)
    return np.array([np.cos(angle),np.sin(angle)*np.exp(1j*site.phase)])


def _phase_anchor(field,expected):
    alignment=np.vdot(expected,field)
    require(abs(alignment)>1.e-9,'The native polarization standard has too little coherent projection to establish reference orientation.')
    return field*np.exp(-1j*np.angle(alignment))/max(float(np.linalg.norm(field)),1.e-9)


def _observed_state_ratios(state):
    light=np.abs(state)**2
    total=float(light.sum())
    if total<=1.e-10:
        return None
    h,v=state
    u=(2*h*np.conj(v)).real/total
    q=(light[0]-light[1])/total
    suppression=float(10*np.log10(max(1.e-12,float(np.min(light)/max(float(np.max(light)),1.e-15)))))
    return float(.5*np.rad2deg(np.arctan2(u,q))), suppression


def measured_optical_analyzer_reference_inputs(case,controls):
    source,asset,card=_read_analyzer_transfer_positions(case,controls)
    measurements=[]
    for item,field,axial in source:
        raw=_observed_state_ratios(field)
        if raw is None:
            continue
        azimuth,leak=raw
        difference=abs((azimuth-item.angle+90.)%180.-90.)
        measurements.append({'original_passive_polarized_reference_identity':item.original,'original_optically_known_input_azimuth_degrees':item.angle,
                             'original_held_optically_known_phase_rad':item.phase,'native_analyzer_calibration_role':item.role,
                             'actual_native_optical_analyzer_Aline':item.station,'measured_native_optical_stokes_azimuth_degrees':azimuth,
                             'actual_native_reconstructed_analyzer_oneway_delay_mm':axial,'actual_native_analyzer_wrong_axis_to_main_power_dB':leak,
                             'actual_natively_observed_analyzer_angle_error_degrees':difference})
    return {'actual_analyzer_reference_card_sha256':case.source.signatures[asset],'original_optical_analyzer_channel_manifest_sha256':case.source.signatures[card],
            'actual_held_polarization_analyzer_native_inputs':measurements}


def _fit_real_leakage(inputs,outputs):
    require(len(inputs)>=3,'Fit analyzer leakage from three actually recorded independently oriented physical standards.')
    design=np.asarray(inputs).T
    measured=np.asarray(outputs).T
    singular=np.linalg.svd(design,compute_uv=False)
    require(singular[-1]>.15*singular[0],'Actual independent native polarization standards do not span both optical analyzer channels.')
    def residual(p):
        transform=(p[:4]+1j*p[4:]).reshape(2,2)
        delta=transform@design-measured
        return np.r_[delta.real.ravel(),delta.imag.ravel()]
    initial=np.r_[np.eye(2).ravel(),np.zeros(4)]
    result=least_squares(residual,initial,loss='soft_l1',f_scale=.035,max_nfev=140)
    matrix=(result.x[:4]+1j*result.x[4:]).reshape(2,2)
    require(result.success and np.linalg.cond(matrix)<6.,'The measured optical analyzer response is not stably invertible.')
    return matrix


def independent_held_polarization_channel_transfer(case,controls):
    source,asset,card=_read_analyzer_transfer_positions(case,controls)
    inputs=[]
    outputs=[]
    independent=[]
    for item,field,axial in source:
        basis=_native_known_polarization(item)
        if item.role=='fit':
            inputs.append(basis)
            outputs.append(_phase_anchor(field,basis))
        elif item.role=='held':
            independent.append((item,field,axial))
    require(bool(independent),'A native analyzer transfer observation needs a separately captured original held polarization standard.')
    matrix=_fit_real_leakage(inputs,outputs)
    threshold=setting(controls,'maximum_actual_held_analyzer_azimuth_residual_degrees',2.1,.001,45.)
    result=[]
    for item,field,axial in independent:
        corrected=np.linalg.solve(matrix,field)
        before=_observed_state_ratios(field)
        after=_observed_state_ratios(corrected)
        if before is None or after is None:
            continue
        delta1=abs((before[0]-item.angle+90.)%180.-90.)
        delta2=abs((after[0]-item.angle+90.)%180.-90.)
        result.append({'original_measured_independent_analyzer_held_id':item.original,'inert_reference_actual_optical_delay_mm':axial,
                       'independent_original_polarizer_known_azimuth_degrees':item.angle,'actual_held_camera_before_azimuth_error_deg':delta1,
                       'actual_held_camera_after_azimuth_error_deg':delta2,'native_held_optical_analyzer_passed_azimuth_tolerance':delta2<=threshold})
    parameters=[[[float(n.real),float(n.imag)] for n in row] for row in matrix]
    return {'native_analyzer_orientation_reference_sha256':case.source.signatures[asset],
            'native_optical_analyzer_camera_material_sha256':case.source.signatures[card],
            'independently_measured_complex_optical_analyzer_conversion':parameters,'optical_original_held_analyzer_output_tests':result}
