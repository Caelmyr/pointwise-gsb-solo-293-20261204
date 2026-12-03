"""Reopen independent optical reference images and documented material witness readings."""

import numpy as np
from scipy.ndimage import find_objects,label

from .archive import native_camera_plane
from .schema import as_id,finite,mapping,member_name,option,ordered,require,setting,whole,xy_crop


def original_witness_inventory(source,controls):
    items=[]
    for name in source.members:
        fields={'asset':name,'actual_bytes':len(source.members[name]),'original_sha256':source.signatures[name]}
        if name.lower().endswith(('.png','.tiff','.tif')):
            image=native_camera_plane(source.asset(name))
            fields.update({'source_kind':'native intensity raster','original_native_geometry':[int(dim) for dim in image.shape],
                           'original_minimum_native_word':int(image.min()),'original_maximum_native_word':int(image.max())})
        elif name.lower().endswith('.json'):
            record=source.document(name)
            fields.update({'source_kind':'optical reference instrument reading','native_original_record_fields':list(record)})
        else:
            fields.update({'source_kind':'retained original optical asset'})
        items.append(fields)
    return {'exact_reference_original_zip_sha256':source.archive_sha,'original_optical_reference_asset_inventory':items,
            'was_procedurally_simulated':source.demonstration}


def measured_witness_native_pixel(source,controls):
    filenames=[name for name in source.members if name.lower().endswith(('.png','.tiff','.tif'))]
    path=controls.get('original_independent_reference_camera_member',filenames[0] if filenames else '')
    require(path in filenames,'Choose a physically retained unsigned optical reference camera image.')
    image=native_camera_plane(source.asset(path))
    x=whole(controls.get('physical_reference_detector_x',image.shape[1]//2),'Original optical reference camera column',0,image.shape[1]-1)
    y=whole(controls.get('physical_reference_detector_y',image.shape[0]//2),'Original optical reference camera row',0,image.shape[0]-1)
    width=whole(controls.get('independently_chosen_reference_pixel_half_radius',1),'Measured original camera reading radius',0,80)
    a,b=max(0,x-width),min(image.shape[1],x+width+1)
    c,d=max(0,y-width),min(image.shape[0],y+width+1)
    local=image[c:d,a:b]
    return {'independent_native_original_camera_sha256':source.signatures[path],'original_reference_camera_coordinate_px':[x,y],
            'native_unsigned_reference_pixel_value':int(image[y,x]),'actual_sampled_reference_camera_rectangle_px':[a,c,b,d],
            'native_unsigned_reference_local_median':float(np.median(local)),'native_reference_original_region_counts':int(local.size),
            'native_reference_camera_region_sample_standard_deviation':float(np.std(local))}


def _witness_calibration(source):
    raw=source.manifest.get('calibrated_independent_witness_assets',{})
    return mapping(raw,'Separate origin, scale and role per independent optical reference camera asset')


def _has_physical_scale(source,asset):
    raw=_witness_calibration(source).get(asset)
    if raw is None:
        return None
    value=mapping(raw,'Independently calibrated optical reference raster')
    x=finite(value.get('original_horizontal_mm_per_native_pixel'),'Independently observed scale in X',.000001,500.)
    y=finite(value.get('original_vertical_mm_per_native_pixel'),'Independently observed scale in Y',.000001,500.)
    return x,y


def witness_bright_features(source,controls):
    option=controls.get('original_independent_reference_camera_member')
    if option is None:
        option=next((name for name in source.members if name.lower().endswith(('.png','.tif','.tiff'))),'')
    asset=member_name(option)
    image=native_camera_plane(source.asset(asset))
    left,top,right,bottom=xy_crop(controls.get('original_witness_feature_search_rectangle_px',[0,0,image.shape[1],image.shape[0]]),image.shape[1],image.shape[0])
    local=image[top:bottom,left:right]
    polar=setting(controls,'native_reference_component_cutoff_fraction',.55,.001,.999)
    observed=local>=polar*65535.
    actual,spots=label(observed)
    minimum=whole(controls.get('minimum_retained_reference_optical_feature_area_px',3),'Actual native witness feature count',1,2000)
    scale=_has_physical_scale(source,asset)
    require(spots<=14000,'Narrow the original witness region to examine its individual native objects.',413)
    components=[]
    for part,extent in enumerate(find_objects(actual),1):
        if extent is None:
            continue
        high,wide=extent
        y,x=np.nonzero(actual[high,wide]==part)
        y=y+high.start
        x=x+wide.start
        if len(x)<minimum:
            continue
        values=local[y,x].astype(float)-polar*65535.
        values=np.maximum(values,1.)
        cx=float(np.average(x,weights=values)+left)
        cy=float(np.average(y,weights=values)+top)
        raw={'native_measured_component_center_xy_px':[cx,cy],'measured_witness_optical_component_area_px':len(y),
             'original_witness_optical_bounding_rectangle_px':[int(x.min()+left),int(y.min()+top),int(x.max()+left),int(y.max()+top)],
             'original_camera_component_unsigned_median':float(np.median(local[y,x]))}
        if scale is not None:
            raw['physically_calibrated_reference_component_dimensions_mm']=[float((x.max()-x.min()+1)*scale[0]),float((y.max()-y.min()+1)*scale[1])]
        components.append(raw)
    components.sort(key=lambda item:item['measured_witness_optical_component_area_px'],reverse=True)
    return {'independent_camera_reference_asset_sha256':source.signatures[asset],'physical_scale_acquired_with_original_witness':scale is not None,
            'actual_qualified_independent_witness_components':components,'actual_original_feature_threshold_fraction':polar}


def _instrument_values(source,controls,asset):
    record=source.document(asset)
    selected=as_id(controls.get('independent_instrument_measurement_group','reference_measurements'),'Actual instrument receipt measurement group')
    exposed=ordered(record.get(selected),'Original numerical instrument observations',1,1300)
    return exposed


def independent_instrument_readings(source,controls):
    available=[name for name in source.members if name.endswith('.json')]
    selected=controls.get('independent_instrument_receipt_member',available[0] if available else '')
    require(selected in available,'Choose an independently recorded optical instrument JSON member.')
    raw=_instrument_values(source,controls,selected)
    result=[]
    for value in raw:
        row=mapping(value,'Independently observed physical reference result')
        name=as_id(row.get('witness_measurement_identity'),'Actual optical reference measurement identity')
        kind=option(row,'physical_unit','mm',('mm','um','degree','rad','nm','rad_mm','ratio','microseconds','ms','dB'))
        observed=finite(row.get('original_reference_value'),'Native independent instrument reading',-1.e12,1.e12)
        error=finite(row.get('original_reference_absolute_error'),'Independent instrument actual error bound',0.,1.e9)
        role=option(row,'original_reference_use','nominal',('nominal','check','held','fit'))
        result.append({'independent_original_witness_reading':name,'observed_native_instrument_value':observed,
                       'independent_original_bounded_interval':[observed-error,observed+error],'separately_recorded_original_unit':kind,
                       'actual_physical_reference_role':role})
    return {'exact_original_optical_instrument_receipt_sha256':source.signatures[selected],'independent_physical_optical_instrument_original_values':result}


def assess_independent_repeatability(source,controls):
    measured=independent_instrument_readings(source,controls)
    data=measured['independent_physical_optical_instrument_original_values']
    names=ordered(controls.get('independent_repeatability_receipt_members',[item['independent_original_witness_reading'] for item in data]),
                  'Original instrument readings for one physically repeated measurement',2,1200)
    actual=[item for item in data if item['independent_original_witness_reading'] in names]
    require(len(actual)==len(names) and len(names)==len(set(names)),'This independent check refers to unique retained instrument readings.')
    units={item['separately_recorded_original_unit'] for item in actual}
    require(len(units)==1,'An optical instrument repeatability check needs the same physical units.')
    values=np.asarray([item['observed_native_instrument_value'] for item in actual])
    center=float(np.median(values))
    low=max(item['independent_original_bounded_interval'][0] for item in actual)
    high=min(item['independent_original_bounded_interval'][1] for item in actual)
    target=setting(controls,'independent_repeatability_maximum_native_span',.006,.00000001,1.e7)
    return {'independent_repetition_receipt_member_sha256':measured['exact_original_optical_instrument_receipt_sha256'],
            'original_measured_witness_value_count':len(values),'original_instrument_reading_unit':next(iter(units)),
            'actual_instrument_median':center,'actual_max_range_on_original_scale':float(np.ptp(values)),
            'actual_repeatability_RMS_relative_to_original_median':float(np.sqrt(np.mean((values-center)**2))),
            'joint_consistent_observed_instrument_interval':[low,high] if low<=high else None,
            'actual_native_repeatability_meets_standard':float(np.ptp(values))<=target}


WITNESS_OPERATIONS={'inventory':original_witness_inventory,'witness-word':measured_witness_native_pixel,'bright-features':witness_bright_features,
                    'instrument-readings':independent_instrument_readings,'instrument-repeatability':assess_independent_repeatability}


def measure_original_witness(source,operation,controls):
    name=as_id(operation,'Independent reference measurement operation')
    require(name in WITNESS_OPERATIONS,'Choose an available independent instrument witness operation.',404)
    return {'independent_witness_workbench_operation':name,'explicitly_simulated_witness':source.demonstration,
            'independent_original_witness_SHA256':source.archive_sha,
            'result':WITNESS_OPERATIONS[name](source,mapping(controls,'Original optical witness operation controls'))}
