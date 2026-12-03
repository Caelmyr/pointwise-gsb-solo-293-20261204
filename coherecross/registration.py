"""Compare documented surface ruler coordinates and original camera-stage calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .archive import native_camera_plane
from .schema import as_id,finite,mapping,member_name,ordered,require,setting,xy_crop


@dataclass(frozen=True)
class GaugeMark:
    tag: str
    x_mm: float
    purpose: str
    x: float | None
    y: float | None
    actual_signal: float | None


def _ruler_mark_centroid(image,rectangle,minimum):
    left,top,right,bottom=rectangle
    area=image[top:bottom,left:right]
    floor=floor_per_region(area)
    relative=area-floor
    strong=np.maximum(relative-minimum,0.)
    use=strong>0
    total=float(strong.sum())
    if total<=1.e-7 or int(use.sum())<3:
        return None,None,None
    center_y,center_x=np.indices(area.shape)
    x=float((strong*center_x).sum()/total)+left
    y=float((strong*center_y).sum()/total)+top
    return x,y,float(relative.max())


def floor_per_region(image):
    return float(np.percentile(image,35.))


def original_optical_stage_ruler_marks(case,controls):
    path=controls.get('native_stage_ruler_independent_camera_reference_card','calibration/native-stage-ruler-reference.json')
    table=case.source.document(path)
    member=member_name(table.get('native_independent_front_surface_ruler_camera_asset'))
    values=native_camera_plane(case.source.asset(member)).astype(float)/65535.
    threshold=setting(controls,'minimum_original_camera_ruler_fiducial_signal',.11,.003,.92)
    marks=[]
    seen=set()
    for item in ordered(table.get('native_independently_gauged_surface_ruler_labels'),'Physical ruler surface marks and independent stage positions',4,250):
        row=mapping(item,'One actually observed and independently gauged surface ruler mark')
        name=as_id(row.get('actual_native_ruler_marker_identity'),'Independent measured optical ruler mark')
        require(name not in seen,'Each physically identified original stage ruler mark must be entered once.')
        seen.add(name)
        target=finite(row.get('independent_gauged_material_plane_coordinate_mm'),'Independent material plane ruler coordinate in mm',-700.,700.)
        use=row.get('original_native_ruler_mark_role')
        require(use in ('fit','held','visual'),'Each ruler mark declares its original fit, held or visible inspection purpose.')
        region=xy_crop(row.get('native_independent_camera_marker_crop_px'),values.shape[1],values.shape[0])
        x,y,intensity=_ruler_mark_centroid(values,region,threshold)
        marks.append(GaugeMark(name,target,use,x,y,intensity))
    return marks,member,path


def exact_original_front_ruler_readings(case,controls):
    records,member,path=original_optical_stage_ruler_marks(case,controls)
    table=[]
    for raw in records:
        table.append({'original_optically_visible_ruler_mark':raw.tag,'known_independent_front_plane_ruler_mm':raw.x_mm,
                      'actual_cam_ruler_marker_native_x_px':raw.x,'actual_cam_ruler_marker_native_y_px':raw.y,
                      'native_confirmed_ruler_intensity':raw.actual_signal,'native_marker_reading_original_role':raw.purpose})
    return {'actual_native_front_surface_ruler_camera_SHA256':case.source.signatures[member],
            'actual_original_front_surface_ruler_receipt_SHA256':case.source.signatures[path],
            'optically_reopened_front_surface_ruler_marks':table}


def _stage_scale_from_observations(points):
    xs=np.asarray([point.x for point in points])
    ys=np.asarray([point.x_mm for point in points])
    shift=float(np.mean(xs))
    require(np.ptp(xs)>3.,'Independent visible material ruler marks span too few total camera pixels.')
    design=np.column_stack([np.ones(len(xs)),xs-shift])
    angle=np.linalg.lstsq(design,ys,rcond=None)[0]
    fit=least_squares(lambda p:design@p-ys,angle,loss='soft_l1',f_scale=.015,max_nfev=140)
    require(fit.success and abs(fit.x[1])>.0001,'Known material plane ruler marks did not establish an independent valid stage scale.')
    return fit.x,shift,float(xs.min()),float(xs.max())


def held_front_ruler_stage_scale(case,controls):
    marks,member,path=original_optical_stage_ruler_marks(case,controls)
    seen=[point for point in marks if point.x is not None]
    fitted=[item for item in seen if item.purpose=='fit']
    held=[item for item in seen if item.purpose=='held']
    require(len(fitted)>=3 and bool(held),'Front-plane ruler calibration needs three actual fitting marks and an independently held visible mark.')
    params,center,left,right=_stage_scale_from_observations(fitted)
    limit=setting(controls,'maximum_actual_held_front_ruler_error_mm',.018,.00001,2.5)
    results=[]
    for point in held:
        observed=float(params[0]+(point.x-center)*params[1])
        error=observed-point.x_mm
        results.append({'independently_held_actual_front_surface_ruler_mark':point.tag,'native_independent_camera_ruler_x_px':point.x,
                        'measured_actual_ruler_prediction_mm':observed,'actual_independent_front_surface_ruler_position_mm':point.x_mm,
                        'actual_original_held_surface_position_error_mm':error,'within_measured_original_front_plane_calibration_span':left<=point.x<=right,
                        'actual_material_surface_ruler_camera_scale_qualified':left<=point.x<=right and abs(error)<=limit})
    return {'native_original_front_ruler_camera_sha256':case.source.signatures[member],
            'independent_front_plane_gauge_sha256':case.source.signatures[path],
            'original_front_plane_ruler_signed_stage_mm_per_pixel':float(params[1]),
            'original_measured_ruler_pixel_range':[left,right],'independently_confirmed_actual_front_plane_ruler_reads':results}


def compare_held_surface_ruler_readings(first,second,controls):
    left,asset1,proof1=original_optical_stage_ruler_marks(first,controls)
    right,asset2,proof2=original_optical_stage_ruler_marks(second,controls)
    one={entry.tag:entry for entry in left if entry.x is not None}
    two={entry.tag:entry for entry in right if entry.x is not None}
    shared=sorted(one.keys()&two.keys())
    require(len(shared)>=2,'Registered surface camera comparison needs common independently named and actually observed original marks.')
    cap=setting(controls,'maximum_native_independent_same_ruler_mark_disagreement_mm',.0008,.00001,.30)
    rows=[]
    for code in shared:
        a,b=one[code],two[code]
        require(abs(a.x_mm-b.x_mm)<=cap,'Shared surface ruler labels carry inconsistent independently established physical coordinates.')
        rows.append({'same_independent_front_surface_marker':code,'first_original_surface_native_XY_px':[a.x,a.y],
                     'second_original_surface_native_XY_px':[b.x,b.y],'actual_native_surface_camera_shift_xy_px':[b.x-a.x,b.y-a.y],
                     'observed_independent_front_surface_coordinate_mm':a.x_mm})
    drift=np.asarray([row['actual_native_surface_camera_shift_xy_px'] for row in rows])
    return {'first_front_surface_camera_original_sha256':first.source.signatures[asset1],'second_front_surface_camera_original_sha256':second.source.signatures[asset2],
            'first_original_ruler_measurement_card_sha256':first.source.signatures[proof1],'second_original_ruler_measurement_card_sha256':second.source.signatures[proof2],
            'observed_front_surface_only_median_translation_px':np.median(drift,axis=0).tolist(),
            'actual_optically_visible_original_front_surface_ruler_comparisons':rows}
