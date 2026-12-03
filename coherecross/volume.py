"""Reconstruct actually sampled parallel optical sections and sparse depth volumes."""

from dataclasses import dataclass,replace

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares

from .archive import native_camera_plane,original_quadrature_plane
from .layer_maps import _layer_windows,_trace_table
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,member_name,option,ordered,require,setting,whole


@dataclass(frozen=True)
class SliceAcquisition:
    identity: str
    stage_y_mm: float
    stage_x_mm: float
    camera_time_ms: float
    record: object
    stage_label: str


def original_volume_frames(case,controls):
    path=controls.get('native_parallel_spectral_sections_card','calibration/parallel-optical-sections.json')
    recorded=case.source.document(path)
    slots=mapping(recorded.get('parallel_optical_stage_axis'),'Independently calibrated parallel optical stage coordinates')
    axis_tolerance=finite(slots.get('recorded_movement_uncertainty_mm'),'Independently measured native lateral stage uncertainty in mm',.00001,10.)
    packets=[]
    used_members=set()
    used_id=set()
    for item in ordered(recorded.get('native_original_spectral_section_files'),'Separate acquired spectral sections in the inert sample volume',2,88):
        value=mapping(item,'Physically separate spectral camera section original')
        identity=as_id(value.get('independent_camera_section_identity'),'Native camera section identity')
        require(identity not in used_id,'Unique original section identities are required within one spectral volume.')
        used_id.add(identity)
        stage=as_id(value.get('independent_contact_stage_scale_id'),'Native spatial instrument calibration identity')
        y=finite(value.get('original_camera_stage_y_mm'),'Original measured transverse stage Y in mm',-400.,400.)
        x=finite(value.get('original_camera_stage_x_start_mm'),'Original first A-line material-stage X in mm',-400.,400.)
        time=finite(value.get('original_stable_read_clock_ms'),'Original spectral section acquisition clock',0.,1.e11)
        real=member_name(value.get('native_section_real_camera_member'))
        quad=value.get('native_section_quadrature_camera_member')
        quad=member_name(quad) if quad is not None else None
        mask=member_name(value.get('native_section_coverage_camera_member'))
        names=[item for item in (real,quad,mask) if item is not None]
        require(len(set(names))==len(names) and not set(names)&used_members,'Each original spectral volume section must use independent acquired members.')
        used_members.update(names)
        signal=native_camera_plane(case.source.asset(real))
        require(signal.shape[1]==case.width,'All physically parallel spectral sections use the same independently calibrated camera bins.')
        complement=original_quadrature_plane(case.source,real,quad,signal)
        admitted=native_camera_plane(case.source.asset(mask),signal.shape,coverage=True)
        subset=replace(case,real_member=real,quadrature_member=quad,coverage_member=mask,
                       original_real=signal,original_quadrature=complement,valid=admitted)
        packets.append(SliceAcquisition(identity,y,x,time,subset,stage))
    packets.sort(key=lambda item:item.stage_y_mm)
    require(all(second.stage_y_mm-first.stage_y_mm>axis_tolerance*2 for first,second in zip(packets,packets[1:])),
            'Original parallel spectral sections cannot be distinguished within the measured stage uncertainty.')
    require(len({section.stage_label for section in packets})==1,'Use the same actual calibrated transverse stage for the measured section stack.')
    return packets,path,axis_tolerance


def volume_capture_inventory(case,controls):
    packets,asset,error=original_volume_frames(case,controls)
    readings=[]
    for capture in packets:
        native=capture.record
        readings.append({'native_camera_section_id':capture.identity,'actual_optical_stage_x_start_mm':capture.stage_x_mm,
                         'separately_measured_optical_stage_y_mm':capture.stage_y_mm,'native_camera_section_clock_ms':capture.camera_time_ms,
                         'native_independent_stage_reference':capture.stage_label,'observed_camera_section_shape':list(native.shape),
                         'original_optical_support_fraction':float(native.valid.mean()),'native_original_has_separate_quadrature':native.original_quadrature is not None,
                         'native_source_camera_file_sha256':native.source.signatures[native.real_member],
                         'original_coverage_camera_file_sha256':native.source.signatures[native.coverage_member]})
    return {'native_original_volume_index_sha256':case.source.signatures[asset],'independently_measured_optical_stage_x_y_repeat_error_mm':error,
            'actual_camera_volume_section_captures':readings}


def _section_selection(packets,controls):
    lookup=controls.get('native_selected_parallel_original_ids')
    if lookup is None:
        return packets
    ids=ordered(lookup,'Original physically acquired optical section IDs',1,len(packets))
    ids=[as_id(item,'Original optical section ID') for item in ids]
    available={packet.identity for packet in packets}
    require(len(ids)==len(set(ids)) and set(ids)<=available,'Every selected depth section must refer to an available original camera acquisition.')
    return [capture for capture in packets if capture.identity in set(ids)]


def _rectify_volume_x(packets,reference_pitch,guard):
    base=min(item.stage_x_mm for item in packets)
    plan={}
    for item in packets:
        extent=(item.stage_x_mm-base)/reference_pitch
        rounded=round(extent)
        require(abs(rounded-extent)*reference_pitch<=guard,'Actual camera sections do not share a lateral grid at independently established stage tolerance.')
        plan[item.identity]=int(rounded)
    count=max(packets[i].record.height+plan[packets[i].identity] for i in range(len(packets)))
    require(count<=6400,'Choose closely positioned actual original sections for a normal volume render.',413)
    return base,plan,count


def _original_projection_axes(controls,sections):
    default=(.16,.23)
    limits=ordered(controls.get('measured_optical_volume_depth_slab_mm',list(default)),'Physically selected optical depth slab',2,2)
    low=finite(limits[0],'First measured volume optical delay in mm',-30.,30.)
    high=finite(limits[1],'Last measured volume optical delay in mm',low+.00001,30.)
    minimum=whole(controls.get('minimum_native_slab_optical_depth_samples',3),'Minimum independent depth samples in optical slab',2,1000)
    choose=[(section.axes>=low)&(section.axes<=high) for section in sections]
    require(all(int(use.sum())>=minimum for use in choose),'A selected volume slab has insufficient actual optical grid support.')
    return choose,(low,high)


def _project_amplitude(profile,method):
    if method=='maximum field':
        return float(np.max(profile))
    if method=='mean intensity':
        return float(np.mean(profile**2))
    return float(np.sqrt(np.mean(profile**2)))


def original_en_face_optical_projection(case,controls):
    packets,asset,error=original_volume_frames(case,controls)
    chosen=_section_selection(packets,controls)
    reconstruct=[native_depth_section(item.record,{**controls,'native_station_interval':[0,item.record.height]}) for item in chosen]
    scan,directions,columns=_rectify_volume_x(chosen,case.spacing_mm,error*2)
    selected,window=_original_projection_axes(controls,reconstruct)
    require(len(chosen)*columns<=650000,'Choose a smaller independently observed image rectangle for en face projection.',413)
    mode=option(controls,'native_optical_slab_projection','maximum field',('maximum field','mean intensity','RMS field'))
    rows=np.zeros((len(chosen),columns))
    mask=np.zeros(rows.shape,dtype=bool)
    for row,(packet,section,bins) in enumerate(zip(chosen,reconstruct,selected)):
        offset=directions[packet.identity]
        target=slice(offset,offset+len(section.support))
        rows[row,target]=np.asarray([_project_amplitude(abs(value[bins]),mode) if present else 0.
                                    for value,present in zip(section.data,section.support)])
        mask[row,target]=section.support
    return {'original_depth_selected_slab_mm':list(window),'actual_original_projection_axis_x_start_mm':scan,
            'actual_original_projection_axis_y_in_spectral_stage_mm':[item.stage_y_mm for item in chosen],
            'original_spectral_optical_projection_x_spacing_mm':case.spacing_mm,'native_volume_projected_strength':rows.tolist(),
            'measured_only_pixels':mask.tolist(),'original_camera_volume_caseids':[item.identity for item in chosen],
            'original_volume_index_sha256':case.source.signatures[asset],'physical_native_optical_projection_mode':mode,
            'measured_volume_projection_sample_count':int(mask.sum())}


def native_volume_cross_section_y(case,controls):
    packets,asset,error=original_volume_frames(case,controls)
    chosen=_section_selection(packets,controls)
    scan,directions,columns=_rectify_volume_x(chosen,case.spacing_mm,error*2)
    physical_x=setting(controls,'selected_native_vertical_slice_material_x_mm',scan+(columns-1)*case.spacing_mm*.5,scan,scan+(columns-1)*case.spacing_mm)
    candidate=int(round((physical_x-scan)/case.spacing_mm))
    actual=scan+candidate*case.spacing_mm
    rows=[]
    for packet in chosen:
        local=candidate-directions[packet.identity]
        row={'original_camera_section':packet.identity,'actual_original_camera_y_stage_mm':packet.stage_y_mm,
             'chosen_nearest_original_camera_x_mm':actual,'original_local_Aline_station':local if 0<=local<packet.record.height else None}
        if not 0<=local<packet.record.height:
            rows.append({**row,'native_measured_section_depths_mm':[],'optically_sampled_cross_slice_amplitudes':[],'original_y_location_optically_available':False})
            continue
        section=native_depth_section(packet.record,{**controls,'native_station_interval':[local,local+1]})
        mask,window=_original_projection_axes(controls,[section])
        bins=mask[0]
        found=bool(section.support[0])
        rows.append({**row,'native_measured_section_depths_mm':section.axes[bins].tolist(),
                     'optically_sampled_cross_slice_amplitudes':abs(section.data[0,bins]).tolist() if found else [],
                     'original_y_location_optically_available':found})
    return {'native_physical_cross_section_material_x_mm':actual,'exact_original_volume_source_sha256':case.source.signatures[asset],
            'actual_cross_camera_y_slice_native_data':rows,
            'captured_y_optical_slice_count':sum(row['original_y_location_optically_available'] for row in rows)}


def _fit_planes(xyz):
    center=xyz[:,:2].mean(axis=0)
    local=xyz[:,:2]-center
    design=np.column_stack([np.ones(len(xyz)),local])
    require(np.linalg.matrix_rank(design)==3,'An actual interface plane requires independent two-axis measured spatial support.')
    estimate=np.linalg.lstsq(design,xyz[:,2],rcond=None)[0]
    outcome=least_squares(lambda p:design@p-xyz[:,2],estimate,loss='soft_l1',f_scale=.004,max_nfev=140)
    require(outcome.success,'Measured original optical section surfaces did not yield a stable plane.')
    deviation=xyz[:,2]-design@outcome.x
    return center,outcome.x,deviation


def spatial_interface_plane_from_measured_volume(case,controls):
    packets,asset,_error=original_volume_frames(case,controls)
    chosen=_section_selection(packets,controls)
    intervals=_layer_windows(controls)
    point_threshold=whole(controls.get('measured_interface_plane_minimum_supported_native_sites',16),'Minimum original optically supported interface samples',6,8000)
    fits=[]
    for field in intervals:
        observed=[]
        for item in chosen:
            reconstructed=native_depth_section(item.record,{**controls,'native_station_interval':[0,item.record.height],'optical_delay_visual_oversample':4})
            mirrors=_trace_table(reconstructed,[field],controls)[0]['native_Aline_reflection_interface_observations']
            observed.extend((item.stage_x_mm+row['original_camera_Aline']*case.spacing_mm,item.stage_y_mm,row['observed_native_interface_optical_delay_mm'])
                            for row in mirrors if row['observed_native_interface_optical_delay_mm'] is not None)
        if len(observed)<point_threshold or len({item[1] for item in observed})<3:
            fits.append({'named_original_interface':field.name,'actual_observed_volume_interface_count':len(observed),
                         'original_interface_fit_available':False})
            continue
        xyz=np.asarray(observed)
        center,plane,error=_fit_planes(xyz)
        fits.append({'named_original_interface':field.name,'actual_measured_volume_points':len(xyz),
                     'original_interface_fit_available':True,'measured_phase_delay_plane_reference_xy_mm':center.tolist(),
                     'actual_plane_optical_intercept_mm':float(plane[0]),'native_optical_slope_x':float(plane[1]),
                     'native_optical_slope_y':float(plane[2]),'physically_measured_largest_native_plane_deviation_mm':float(np.max(np.abs(error))),
                     'original_optical_plane_measured_sites_with_deviation':np.column_stack([xyz,error]).tolist()})
    return {'actual_volume_index_sha256':case.source.signatures[asset],'native_volume_interface_observations':fits}


def measured_volume_projection_islands(case,controls):
    image=original_en_face_optical_projection(case,controls)
    values=np.asarray(image['native_volume_projected_strength'])
    seen=np.asarray(image['measured_only_pixels'])
    floor=setting(controls,'minimum_original_en_face_island_signal',.012,.00001,1.)
    y=np.asarray(image['actual_original_projection_axis_y_in_spectral_stage_mm'])
    require(len(y)>=2,'Actual optical islands need multiple independently positioned original camera sections.')
    chamber=setting(controls,'original_accepted_neighboring_section_spacing_mm',.15,.0001,10.)
    gaps=np.flatnonzero(np.diff(y)>chamber)+1
    output=[]
    for indices in np.split(np.arange(len(y)),gaps):
        native=(values[indices]>=floor)&seen[indices]
        labels,count=label(native)
        for island in range(1,count+1):
            row,col=np.nonzero(labels==island)
            if len(row)<2:
                continue
            actual_y=y[indices[row]]
            actual_x=image['actual_original_projection_axis_x_start_mm']+col*case.spacing_mm
            output.append({'distinct_observed_island_native_point_count':len(row),
                           'original_axis_optical_body_bounds_mm':[float(actual_x.min()),float(actual_y.min()),float(actual_x.max()),float(actual_y.max())],
                           'measured_native_island_optical_response_median':float(np.median(values[indices[row],col])),
                           'actual_distinct_captured_y_sections':int(np.unique(row).size)})
    output.sort(key=lambda item:item['distinct_observed_island_native_point_count'],reverse=True)
    return {'original_section_intergroup_breaks':gaps.tolist(),'observed_optical_projection_islands':output,
            'exact_camera_volume_index_sha256':image['original_volume_index_sha256'],'minimum_island_sample_strength':floor,
            'largest_allowed_actual_neighbor_stage_spacing_mm':chamber}
