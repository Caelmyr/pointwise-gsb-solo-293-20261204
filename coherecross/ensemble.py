"""Combine and compare repeated native optical sections on an independently registered stage."""

from dataclasses import dataclass,replace

import numpy as np
from scipy.stats import median_abs_deviation

from .archive import native_camera_plane,original_quadrature_plane
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,member_name,option,ordered,require,setting,whole


@dataclass(frozen=True)
class Frame:
    identity: str
    original_stage_position: float
    timestamp: float
    recording: object
    independent_geometry_id: str


def open_repeated_native_views(case,controls):
    asset=controls.get('native_repeated_scan_inventory_card','calibration/repeated-optical-sections.json')
    raw=case.source.document(asset)
    original=[]
    all_members=set()
    all_ids=set()
    for item in ordered(raw.get('original_native_repeated_interferograms'),'Physically revisited spectral section originals',2,45):
        reference=mapping(item,'One measured repeat camera spectral section')
        identity=as_id(reference.get('independent_camera_original_identity'),'Actual spectral repeat identity')
        require(identity not in all_ids,'The original repeat section roster contains duplicate original IDs.')
        all_ids.add(identity)
        scale=as_id(reference.get('independent_registered_material_stage'),'Original rigid fixture alignment reference')
        offset=finite(reference.get('physically_recorded_material_stage_origin_mm'),'Original measured along-track stage origin in mm',-450.,450.)
        timestamp=finite(reference.get('original_native_scan_timer_ms'),'Original spectral camera read time in ms',0.,1.e11)
        real=member_name(reference.get('actual_camera_real_frame'))
        quad=reference.get('actual_camera_quadrature_frame')
        complex_=member_name(quad) if quad is not None else None
        mask=member_name(reference.get('actual_camera_observed_availability'))
        names=[name for name in (real,complex_,mask) if name is not None]
        require(len(names)==len(set(names)) and not set(names)&all_members,'Each repeat optical section needs a distinct real, quadrature and coverage member.')
        all_members.update(names)
        photo=native_camera_plane(case.source.asset(real))
        require(photo.shape[1]==case.width,'The optical capture repeat must use the same exact original wavenumber sampling detector.')
        quadrature=original_quadrature_plane(case.source,real,complex_,photo)
        support=native_camera_plane(case.source.asset(mask),photo.shape,True)
        original.append(Frame(identity,offset,timestamp,replace(case,original_real=photo,original_quadrature=quadrature,
                                                             real_member=real,quadrature_member=complex_,coverage_member=mask,valid=support),scale))
    original.sort(key=lambda row:row.timestamp)
    require(len({item.independent_geometry_id for item in original})==1 and len({item.timestamp for item in original})==len(original),
            'Repeated sections need distinct native clocks and the same separately registered material stage.')
    return original,asset


def _selected_repeats(series,controls):
    current=controls.get('original_repeat_selected_native_camera_ids')
    if current is None:
        return series
    values=[as_id(name,'Native repeated optical frame ID') for name in ordered(current,'Actual repeated spectral raw captures',2,len(series))]
    available={one.identity for one in series}
    require(set(values)<=available and len(set(values))==len(values),'Select distinct retained original optical sections.')
    return [row for row in series if row.identity in values]


def _aligned_original_repeat_slices(series,case,controls):
    spacing=case.spacing_mm
    start=min(item.original_stage_position for item in series)
    tolerance=setting(controls,'original_repeat_stage_maximum_registered_position_error_mm',.001,.00001,.49*spacing)
    segments={}
    for item in series:
        nominal=(item.original_stage_position-start)/spacing
        rounded=round(nominal)
        require(abs(rounded-nominal)*spacing<=tolerance,'Independently measured stage registration exceeds the optical camera grid alignment tolerance.')
        segments[item.identity]=(int(rounded),int(rounded)+item.recording.height)
    union_begin=min(one for one,two in segments.values())
    union_end=max(two for one,two in segments.values())
    count=union_end-union_begin
    require(count<=2400,'The explicitly registered optical repeat area is too wide.',413)
    clipped=[]
    for entry in series:
        section=native_depth_section(entry.recording,{**controls,'native_station_interval':[0,entry.recording.height]})
        a,b=segments[entry.identity]
        clipped.append((entry,section,a-union_begin,b-union_begin))
    x=start+union_begin*spacing
    return clipped,x,count


def _captured_selected_depths(section,controls):
    low=setting(controls,'first_optical_depth_for_native_repeats',.06,-15.,15.)
    high=setting(controls,'last_optical_depth_for_native_repeats',.78,low+.002,15.)
    selected=(section.axes>=low)&(section.axes<=high)
    require(int(selected.sum())>=4,'Use a physical optical depth interval visible to every repeated spectrometer acquisition.')
    return selected


def _image_stack(case,controls):
    source,asset=open_repeated_native_views(case,controls)
    aligned,stage,total_x=_aligned_original_repeat_slices(_selected_repeats(source,controls),case,controls)
    first=aligned[0][1]
    signed=first.signed_by_original_quadrature
    Keep=_captured_selected_depths(first,controls)
    actual_axes=first.axes[Keep]
    require(len(aligned)*len(actual_axes)*total_x<=8_000_000,'Use fewer optical repeat acquisitions or a narrower depth range.',413)
    data=np.empty((len(aligned),len(actual_axes),total_x),np.float32)
    data[:]=np.nan
    identities=[]
    for index,(frame,current,a,b) in enumerate(aligned):
        require(signed==current.signed_by_original_quadrature and np.array_equal(first.axes,current.axes),
                'Optical repeat depth axes must have the same native signed camera quadrant and transform sampling.')
        measured=np.abs(current.data[:,Keep]).T
        data[index,:,a:b]=np.where(current.support[None,:],measured,np.nan)
        identities.append({'native_original_repeat_id':frame.identity,'exact_native_repeat_camera_SHA256':frame.recording.source.signatures[frame.recording.real_member],
                           'independent_optical_capture_timestamp_ms':frame.timestamp,'actual_stage_origin_mm':frame.original_stage_position,
                           'native_registered_camera_field_union_columns':[a,b],'actual_independently_supported_original_Aline_count':int(current.support.sum())})
    return data,stage,actual_axes,identities,asset


def original_repeated_section_inventory(case,controls):
    source,asset=open_repeated_native_views(case,controls)
    sections=[]
    for row in source:
        record=row.recording
        sections.append({'observed_repeat_camera_identity':row.identity,'original_camera_real_capture_member_sha256':record.source.signatures[record.real_member],
                         'original_camera_coverage_member_sha256':record.source.signatures[record.coverage_member],
                         'native_original_repeat_observation_time_ms':row.timestamp,
                         'actual_same_fixture_stage_reference':row.independent_geometry_id,
                         'native_verified_material_origin_mm':row.original_stage_position,
                         'original_camera_repeated_spectral_plane_shape':list(record.shape),
                         'fraction_of_independently_observed_native_optical_bins':float(np.mean(record.valid))})
    return {'actual_original_independent_repeat_catalog_sha256':case.source.signatures[asset],
            'native_repeated_original_spectral_records':sections}


def measured_repeated_section_stack(case,controls):
    stack,x,axes,sources,asset=_image_stack(case,controls)
    required=whole(controls.get('original_repeated_statistic_minimum_measured_frames',2),'Minimum number of independently recorded camera repeats',1,len(stack))
    choice=option(controls,'original_repeat_image_compounding','median field',('median field','mean intensity','mean field'))
    supported=np.isfinite(stack)
    counts=supported.sum(axis=0)
    native=counts>=required
    output=np.zeros(counts.shape,np.float32)
    if native.any():
        reduced=stack[:,native]
        if choice=='median field':
            output[native]=np.nanmedian(reduced,axis=0)
        elif choice=='mean intensity':
            output[native]=np.nanmean(reduced*reduced,axis=0)
        else:
            output[native]=np.nanmean(reduced,axis=0)
    return {'original_repeat_ensemble_section_index_sha256':case.source.signatures[asset],'measured_only_pixels':native.tolist(),
            'minimum_distinct_native_camera_repeats':required,'repeat_statistic_on_measured_native_reflections':choice,
            'compounded_native_amplitude_by_station_and_delay':output.tolist(),
            'physical_optical_delay_axes_mm':axes.tolist(),'first_material_stage_x_mm':x,'actual_material_stage_camera_pitch_mm':case.spacing_mm,
            'independent_camera_repetition_counts':counts.tolist(),'actual_original_camera_repeat_sources':sources,
            'independently_sampled_qualified_repeat_pixels':int(native.sum())}


def repeated_optical_image_disagreement(case,controls):
    stack,x,axes,sources,asset=_image_stack(case,controls)
    minimum=whole(controls.get('original_repeat_stability_minimum_measured_frames',2),'Minimum supported actual repeats per measurement',2,len(stack))
    valid=np.isfinite(stack).sum(axis=0)>=minimum
    require(valid.any(),'The original camera repeats do not share measured physical optical image support.')
    samples=stack[:,valid]
    median=np.nanmedian(samples,axis=0)
    deviation=median_abs_deviation(samples,axis=0,nan_policy='omit',scale='normal')
    signal=setting(controls,'minimum_spatial_repeatability_optical_reflection_magnitude',.01,.0001,.5)
    chosen=median>=signal
    ratio=np.zeros(deviation.shape,np.float32)
    ratio[chosen]=deviation[chosen]/median[chosen]
    noise=np.zeros(valid.shape,np.float32)
    noise[valid]=ratio
    informative=samples[:,chosen]
    cohort=[]
    for index,source in enumerate(sources):
        dif=informative[index]-median[chosen]
        use=np.isfinite(dif)
        cohort.append({**source,'original_repeated_coherent_section_difference_RMS':float(np.sqrt(np.mean(dif[use]**2))) if use.any() else None,
                       'actual_physically_measured_high_signal_comparable_pixels':int(use.sum())})
    return {'native_optical_source_repeat_catalog_sha256':case.source.signatures[asset],'actual_observed_repeat_variation_relative_to_signal':noise.tolist(),
            'repeat_camera_evidence_mask':valid.tolist(),'actual_observed_native_repeat_delay_axes_mm':axes.tolist(),
            'first_original_repeat_material_x_mm':x,'actual_material_stage_camera_pitch_mm':case.spacing_mm,'observed_native_repeat_frame_disagreement':cohort,
            'original_held_camera_reflection_comparison_amplitude_floor':signal}
