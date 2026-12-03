"""Isolate nuisance reflections using separately observed blocked-path optical originals."""

from dataclasses import dataclass,replace

import numpy as np

from .archive import native_camera_plane,original_quadrature_plane
from .axial import _parabolic_position
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,member_name,ordered,require,setting


@dataclass(frozen=True)
class Blocked:
    identity: str
    chamber: str
    stand: str
    probe: str
    time: float
    source: object


def independent_stray_reference_captures(case,controls):
    path=controls.get('independent_blocked_path_reference_manifest','calibration/native-blocked-path-reflections.json')
    raw=case.source.document(path)
    output=[]
    used=set()
    locations=set()
    for values in ordered(raw.get('native_reference_path_blocked_originals'),'Independently recorded blocked-path optical reference observations',2,40):
        row=mapping(values,'Recorded independent optics dark sample and reference-arm blocked raw')
        identity=as_id(row.get('original_independent_blocked_path_capture_id'),'Physically distinct blocked-path optical capture identity')
        require(identity not in locations,'Only use unique original positions in the blocked light reference scan.')
        locations.add(identity)
        chamber=as_id(row.get('independent_dark_material_chamber_identity'),'Independent optically blocked reference chamber')
        stand=as_id(row.get('original_reference_path_setup_identity'),'Corresponding original optical path fixture')
        probe=as_id(row.get('original_native_probe_identity'),'Physical original optical probe channel')
        time=finite(row.get('original_reference_capture_clock_ms'),'Independent original optical reference capture time',0.,1.e11)
        photo=member_name(row.get('native_real_blocked_spectrum'))
        img=row.get('native_quadrature_blocked_spectrum')
        quad=member_name(img) if img is not None else None
        support=member_name(row.get('measured_native_blocked_optical_camera_coverage'))
        paths=[name for name in (photo,quad,support) if name is not None]
        require(len(set(paths))==len(paths) and not set(paths)&used,'Blocked optical reference scans require separate genuine real, quadrature and mask original files.')
        used.update(paths)
        camera=native_camera_plane(case.source.asset(photo))
        require(camera.shape[1]==case.width,'The actual blocked-path optical camera must share native wavenumbers with the material scan.')
        auxiliary=original_quadrature_plane(case.source,photo,quad,camera)
        mask=native_camera_plane(case.source.asset(support),camera.shape,coverage=True)
        original=replace(case,real_member=photo,quadrature_member=quad,coverage_member=support,original_real=camera,
                         original_quadrature=auxiliary,valid=mask)
        output.append(Blocked(identity,chamber,stand,probe,time,original))
    require(len({row.time for row in output})==len(output),'Blocked path reference originals require physically distinct read times.')
    return output,path


def _separately_observed_stray_regions(case,controls):
    reference=controls.get('native_blocked_path_reference_delay_windows_mm',[[.085,.115],[.265,.289],[.489,.524]])
    output=[]
    for n,span in enumerate(ordered(reference,'Native actual reflection chambers and depth windows',1,24),1):
        a,b=ordered(span,'Actual observed reflection-free space depth interval',2,2)
        one=finite(a,'Native stray optical reflection lower depth endpoint',-8.,8.)
        two=finite(b,'Native stray optical reflection upper depth endpoint',one+.0001,8.)
        require(not any(max(one,first)<min(two,last) for _,first,last in output),'Choose disjoint native optical nuisance reflection windows.')
        output.append((n,one,two))
    return output


def _blocked_depth_origins(reference,chosen,controls):
    native=native_depth_section(reference.source,{**controls,'native_station_interval':[0,reference.source.height],'optical_delay_visual_oversample':8})
    result=[]
    minimum_ratio=setting(controls,'minimum_original_blocked_detector_depth_SNR',6.,1.,150.)
    floor=setting(controls,'maximum_blocked_path_permitted_original_optical_amplitude',.012,.0001,.5)
    for plane,start,stop in chosen:
        interest=np.flatnonzero((native.axes>=start)&(native.axes<=stop))
        rest=(np.abs(native.axes)>.045)&~((native.axes>=start-.03)&(native.axes<=stop+.03))
        require(len(interest)>=5 and int(rest.sum())>=15,'Select original blocked-path reflection windows on actually supported optical delay coordinates.')
        readings=[]
        for number,(values,observed) in enumerate(zip(native.data,native.support)):
            if not observed:
                continue
            absolute=np.abs(values)
            maximum=int(interest[np.argmax(absolute[interest])])
            peak=float(absolute[maximum])
            noise=max(1.e-10,float(np.median(absolute[rest])))
            if peak/noise>=minimum_ratio:
                readings.append({'actual_original_camera_Aline':number,'physically_observed_stray_depth_mm':_parabolic_position(native.axes,absolute,maximum),
                                 'native_optical_nuisance_reflection_amplitude':peak,'measured_actual_nuisance_reflection_SNR':peak/noise,
                                 'original_blocked_reference_exceeds_optical_budget':peak>floor})
        result.append({'original_one_way_optical_nuisance_window':plane,'independent_window_first_last_mm':[start,stop],
                       'physical_blocked_reference_qualified_camera_sites':int(native.support.sum()),
                       'observed_blocked_path_coherent_reflectors':readings})
    return result


def observed_native_reference_path_ghosts(case,controls):
    originals,path=independent_stray_reference_captures(case,controls)
    windows=_separately_observed_stray_regions(case,controls)
    results=[]
    for captured in originals:
        inspected=_blocked_depth_origins(captured,windows,controls)
        results.append({'observed_original_blocked_path_capture_id':captured.identity,'independent_blocker_setup':captured.chamber,
                        'measured_optical_reference_path':captured.stand,'original_native_optical_probe':captured.probe,
                        'reference_camera_original_timer_ms':captured.time,'exact_original_blocked_path_camera_SHA256':case.source.signatures[captured.source.real_member],
                        'optical_blocked_measured_native_axial_windows':inspected})
    return {'actual_original_blocked_path_reference_inventory_sha256':case.source.signatures[path],
            'native_original_blocked_coherent_reflection_observations':results}


def supported_reference_path_stability(case,controls):
    calculated=observed_native_reference_path_ghosts(case,controls)
    paths=calculated['native_original_blocked_coherent_reflection_observations']
    mirrors={}
    for bench in paths:
        probe=(bench['original_native_optical_probe'],bench['measured_optical_reference_path'],bench['independent_blocker_setup'])
        for window in bench['optical_blocked_measured_native_axial_windows']:
            desired=(probe,window['original_one_way_optical_nuisance_window'])
            for value in window['observed_blocked_path_coherent_reflectors']:
                mirrors.setdefault(desired,{}).setdefault(bench['observed_original_blocked_path_capture_id'],[]).append(value)
    threshold=setting(controls,'maximum_ghost_centroid_drift_across_original_blocked_captures_mm',.006,.00001,.4)
    output=[]
    for (probe,number),stocks in sorted(mirrors.items()):
        centers=[]
        intensity=[]
        for capture,rows in stocks.items():
            median=float(np.median([unit['physically_observed_stray_depth_mm'] for unit in rows]))
            amplitude=float(np.median([unit['native_optical_nuisance_reflection_amplitude'] for unit in rows]))
            centers.append((capture,median))
            intensity.append(amplitude)
        spread=float(np.ptp([median for _,median in centers])) if len(centers)>=2 else None
        output.append({'physically_distinct_stray_reflection_window':number,'native_reference_probe':probe[0],
                       'independently_blocked_original_optical_path':probe[1],'independent_dark_optical_chamber':probe[2],
                       'native_stray_depth_over_original_independent_captures':centers,
                       'native_observed_reference_path_median_ghost_amplitudes':intensity,
                       'physically_measured_blocked_reflection_drift_mm':spread,
                       'independent_camera_observed_stable_ghost':spread is not None and spread<=threshold})
    return {'independent_original_ghost_capture_inventory_sha256':calculated['actual_original_blocked_path_reference_inventory_sha256'],
            'actual_sampled_ghost_repeatability_with_optically_blocked_path':output,'independent_axial_stability_tolerance_mm':threshold}
