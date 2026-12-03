"""Qualify originally observed laminate inspection zones with measured spatial and optical budgets."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects,label

from .layer_maps import interval_between_native_interfaces
from .schema import as_id,finite,mapping,option,ordered,require,setting,whole
from .volume import original_en_face_optical_projection


@dataclass(frozen=True)
class InspectionZone:
    name: str
    x: tuple
    y: tuple
    optical_limit: float
    minimum_sites: int
    approval: str


def _original_optical_zone_bounds(case,controls):
    name=controls.get('native_en_face_inspection_zone_card','calibration/optical-section-inspection-zones.json')
    source=case.source.document(name)
    output=[]
    for zone in ordered(source.get('native_material_inspection_zones'),'Independently dimensioned optical material zones',1,75):
        row=mapping(zone,'One retained original material area boundary and intensity specification')
        identity=as_id(row.get('optical_qualification_zone_identity'),'Native optical material inspection zone')
        first,last=ordered(row.get('original_physically_measured_zone_x_mm'),'Measured physical material zone X limits',2,2)
        low=finite(first,'First physical material X boundary in mm',-700.,700.)
        high=finite(last,'Last physical material X boundary in mm',low+.0001,700.)
        first,last=ordered(row.get('original_physically_measured_zone_y_mm'),'Measured physical material zone Y limits',2,2)
        front=finite(first,'First physical material Y boundary in mm',-700.,700.)
        behind=finite(last,'Last physical material Y boundary in mm',front+.0001,700.)
        budget=finite(row.get('minimum_required_section_reflection_strength'),'Minimum actual coherent return in inspected original zone',.00001,1.)
        samples=whole(row.get('minimum_physically_observed_zone_pixels'),'Original required measured optical zone samples',2,500000)
        use=option(row,'original_zone_evidence_mode','margin',('margin','interruption'))
        require(identity not in {block.name for block in output},'Each physically distinct optical inspection scope needs one unique identity.')
        output.append(InspectionZone(identity,(low,high),(front,behind),budget,samples,use))
    return output,name


def _witnessed_zone_masks(image):
    values=np.asarray(image['native_volume_projected_strength'])
    available=np.asarray(image['measured_only_pixels'])
    shift=image['actual_original_projection_axis_x_start_mm']
    scale=image['original_spectral_optical_projection_x_spacing_mm']
    x=shift+np.arange(values.shape[1])*scale
    y=np.array(image['actual_original_projection_axis_y_in_spectral_stage_mm'])
    return values,available,x,y


def _physical_component_justification(observed_bad,portion,x,y):
    body,areas=label(observed_bad)
    output=[]
    for index,extent in enumerate(find_objects(body),1):
        if extent is None:
            continue
        first,last=extent
        selection=body[first,last]==index
        enough=int(selection.sum())
        if enough==0:
            continue
        yy,xx=np.nonzero(selection)
        xx=xx+last.start
        yy=yy+first.start
        warning=portion[yy,xx]
        output.append({'fully_observed_native_material_interruptions_px':enough,
                       'measured_bounding_region_for_native_optical_interruption_mm':[float(x[xx].min()),float(y[yy].min()),float(x[xx].max()),float(y[yy].max())],
                       'original_observation_minimum_native_strength':float(np.min(warning))})
    return sorted(output,key=lambda region:region['fully_observed_native_material_interruptions_px'],reverse=True)


def native_en_face_zone_qualification(case,controls):
    selected,path=_original_optical_zone_bounds(case,controls)
    image=original_en_face_optical_projection(case,controls)
    observed,touched,x,y=_witnessed_zone_masks(image)
    seen_floor=setting(controls,'minimum_native_optically_observed_inspection_zone_ratio',.84,.01,1.)
    maximum_gap=setting(controls,'maximum_adjacent_measured_zone_row_gap_mm',.155,.0001,25.)
    max_bad=whole(controls.get('maximum_allowed_original_weak_reflection_island_pixels',4),'Maximum actual weak optical interruption cluster size',1,30000)
    groups=np.split(np.arange(len(y)),np.flatnonzero(np.diff(y)>maximum_gap)+1)
    result=[]
    for item in selected:
        cover_x=(x>=item.x[0])&(x<=item.x[1])
        cover_y=(y>=item.y[0])&(y<=item.y[1])
        locate=cover_y[:,None]&cover_x[None,:]
        sampled=locate&touched
        measured=int(sampled.sum())
        expected=int(locate.sum())
        weak=sampled&(observed<item.optical_limit)
        components=[]
        for row in groups:
            for component in _physical_component_justification(weak[row],observed[row],x,y[row]):
                components.append(component)
        connected=max([portion['fully_observed_native_material_interruptions_px'] for portion in components],default=0)
        ratio=measured/max(1,expected)
        if measured<item.minimum_sites or ratio<seen_floor:
            decision='insufficient measured detector support in native slab inspection zone'
        elif (item.approval=='margin' and weak.any()) or (item.approval=='interruption' and connected>max_bad):
            decision='observed coherent optical return outside native zone specification'
        else:
            decision='observed coherent optical samples within native zone specification'
        result.append({'original_en_face_material_inspection_zone':item.name,'measured_material_zone_XY_mm':[*item.x,*item.y],
                       'physically_required_minimum_en_face_reflection':item.optical_limit,
                       'actual_qualified_original_native_camera_pixels':measured,'original_native_zone_grid_points':expected,
                       'actual_optical_zone_sampled_fraction':ratio,'original_weak_independent_camera_sites':int(weak.sum()),
                       'native_weak_return_interruption_regions':components,
                       'native_optical_zone_qualification':decision})
    return {'native_slab_original_projection_depth_mm':image['original_depth_selected_slab_mm'],
            'physical_optical_zone_original_specification_sha256':case.source.signatures[path],
            'native_en_face_original_zone_qualification_observations':result}


def _original_post_process_contract(case,controls):
    path=controls.get('independent_layer_qualification_gauge_card','calibration/native-material-layer-tolerances.json')
    raw=case.source.document(path)
    zones=[]
    for item in ordered(raw.get('optical_layer_spacing_inert_material_contract'),'Ordinary actual measured native layer specification zones',1,75):
        row=mapping(item,'Original selected material layer spacing specification')
        title=as_id(row.get('registered_original_material_zone'),'Optical material inspection zone code')
        x1,x2=ordered(row.get('original_camera_station_range_inclusive'),'Original measured A-line station limits',2,2)
        left=case.station(x1)
        right=case.station(x2)
        require(right>=left,'Native optical material specification has a reversed A-line field.')
        low,high=ordered(row.get('actual_gauge_layer_thickness_allowances_mm'),'Actual independent physical layer thickness limits',2,2)
        lo=finite(low,'Original minimum layer thickness tolerance',.0001,5.)
        hi=finite(high,'Original maximum layer thickness tolerance',lo+.00001,10.)
        index=finite(row.get('actual_independently_verified_group_index'),'Independent original material group delay index',1.,4.5)
        delta=finite(row.get('actual_independent_index_error_bound'),'Independent material refractometry uncertainty',0.,min(.5,.3*index))
        coverage=finite(row.get('physically_required_minimum_camera_sample_fraction'),'Actual camera material qualification sample support ratio',.01,1.)
        zones.append({'identity':title,'range':[left,right],'tolerance':[lo,hi],'index':index,'delta':delta,'coverage':coverage})
    return zones,path


def ordinary_single_view_layer_verification(case,controls):
    specification,asset=_original_post_process_contract(case,controls)
    measured=interval_between_native_interfaces(case,controls)
    sources=measured['actual_native_layer_spacing_profile']
    by_line={row['original_camera_Aline']:row for row in sources}
    optical_measurement_error=setting(controls,'independent_material_single_view_path_error_mm',.0006,.000001,.06)
    groups=[]
    for region in specification:
        one,two=region['range']
        lower,upper=region['tolerance']
        n,d=region['index'],region['delta']
        checked=[]
        for station in range(one,two+1):
            evidence=by_line.get(station)
            native=evidence['optical_oneway_interface_separation_mm'] if evidence else None
            if native is None:
                checked.append({'material_Aline_station':station,'physical_thickness_bound_mm':None,'measured_material_station_status':'unobserved'})
                continue
            a=max(0.,native-optical_measurement_error)/(n+d)
            b=(native+optical_measurement_error)/(n-d)
            if lower<=a and b<=upper:
                status='supported within dimensional tolerance'
            elif b<lower or a>upper:
                status='supported outside dimensional tolerance'
            else:
                status='actual uncertainty spans dimensional tolerance'
            checked.append({'material_Aline_station':station,'optical_oneway_original_layer_range_mm':native,'physical_thickness_bound_mm':[a,b],
                            'measured_material_station_status':status})
        proper=sum(point['measured_material_station_status']=='supported within dimensional tolerance' for point in checked)
        no=sum(point['measured_material_station_status']=='supported outside dimensional tolerance' for point in checked)
        amount=sum(point['physical_thickness_bound_mm'] is not None for point in checked)/len(checked)
        qualification='sample coverage below specified threshold' if amount<region['coverage'] else ('actual outside site requires inspection' if no else
                        ('observed qualified thickness' if proper/len(checked)>=region['coverage'] else 'some measured intervals still inconclusive'))
        groups.append({'original_independently_specified_laminate_zone':region['identity'],'original_required_thickness_window_mm':[lower,upper],
                       'original_material_group_index_used':n,'actual_native_station_qualified_count':proper,'actual_measured_outside_station_count':no,
                       'camera_observed_layer_zone_fraction':amount,'ordinary_native_layer_qualification':qualification,
                       'original_physical_site_layer_geometry':checked})
    return {'original_native_layer_specification_sha256':case.source.signatures[asset],'physical_optical_single_view_path_error_mm':optical_measurement_error,
            'actual_original_single_view_zone_results':groups}
