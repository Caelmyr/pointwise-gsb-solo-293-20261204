"""Measure observable interface continuity, spacing, and coverage across original sections."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks

from .axial import _parabolic_position
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting,whole


@dataclass(frozen=True)
class LayerWindow:
    name: str
    low: float
    high: float
    initial: float | None
    max_movement: float


def _layer_windows(controls):
    section=controls.get('named_original_optical_interface_windows',
                         [{'interface_id':'front','observed_optical_depth_window_mm':[.14,.25]},
                          {'interface_id':'rear','observed_optical_depth_window_mm':[.48,.74]}])
    result=[]
    for values in ordered(section,'Physically selected optical interface windows',1,8):
        row=mapping(values,'One physically selected original reflectance ridge')
        symbol=as_id(row.get('interface_id'),'Physically selected section interface ID')
        require(symbol not in {layer.name for layer in result},'Choose a unique name for each physical interface window.')
        span=ordered(row.get('observed_optical_depth_window_mm'),'Actually observed optical interface depth interval',2,2)
        first=finite(span[0],'First selected optical interface delay',-10.,10.)
        last=finite(span[1],'Final selected optical interface delay',first+.00001,10.)
        if row.get('independently_declared_first_delay_mm') is None:
            expected=None
        else:
            expected=finite(row['independently_declared_first_delay_mm'],'Documented actual interface seed in mm',first,last)
        max_move=finite(row.get('maximum_adjacent_site_optical_movement_mm',.021),'Maximum admissible adjacent observed layer jump',.0001,2.)
        result.append(LayerWindow(symbol,first,last,expected,max_move))
    intervals=sorted(result,key=lambda item:item.low)
    require(all(one.high<two.low for one,two in zip(intervals,intervals[1:])),
            'Separate named interfaces require distinct native optical support bands.')
    return result


def _candidate_ridge(section,field):
    selected=np.flatnonzero((section.axes>=field.low)&(section.axes<=field.high))
    require(len(selected)>=4,'The active layer window has too few originally sampled optical depths.')
    return selected


def _priority_peak(indices,axis,signal,strength,prev,maximum):
    candidates,_=find_peaks(signal[indices],prominence=.25*strength)
    peaks=indices[candidates]
    if len(peaks)==0:
        return None
    available=peaks[signal[peaks]>=strength]
    if prev is not None:
        nearby=np.abs(axis[available]-prev)<=maximum
        available=available[nearby]
    if not len(available):
        return None
    value=int(available[np.argmax(signal[available])])
    return _parabolic_position(axis,signal,value),float(signal[value])


def _ridge_measurements(section,window,controls):
    candidate=_candidate_ridge(section,window)
    observed_floor=setting(controls,'minimum_native_layer_curve_magnitude',.007,.0001,.65)
    gap_reset=whole(controls.get('allowed_broken_original_layer_station_gap',2),'Original undetected optical station reset length',1,40)
    prior=window.initial
    missing=0
    rows=[]
    for index,(curve,actual) in enumerate(zip(section.data,section.support)):
        station=section.sample_station_origin+index
        if not actual:
            current=None
            problem='original spectral station lacks optical support'
        else:
            current=_priority_peak(candidate,section.axes,abs(curve),observed_floor,prior,window.max_movement)
            problem='measured interface is insufficient or outside declared adjacent depth motion'
        if current is None:
            missing+=1
            if missing>=gap_reset:
                prior=None
            rows.append({'original_camera_Aline':station,'observed_native_interface_optical_delay_mm':None,
                         'measured_qualified_interface_magnitude':None,'physical_interface_observation':problem})
            continue
        prior=current[0]
        missing=0
        rows.append({'original_camera_Aline':station,'observed_native_interface_optical_delay_mm':prior,
                     'measured_qualified_interface_magnitude':current[1],'physical_interface_observation':'observed'})
    return rows


def _observed_ranges(rows,key):
    present=np.array([row.get(key) is not None for row in rows])
    edges=np.flatnonzero(np.diff(np.r_[False,present,False]))
    runs=[]
    for start,stop in edges.reshape(-1,2):
        one=rows[int(start)]
        two=rows[int(stop)-1]
        runs.append([one['original_camera_Aline'],two['original_camera_Aline']])
    return runs


def trace_native_internal_reflectors(case,controls):
    reconstruction=native_depth_section(case,{**controls,'optical_delay_visual_oversample':4})
    return {'actual_camera_source_sha256':case.source.archive_sha,'measured_optical_Aline_material_pitch_mm':case.spacing_mm,
            'original_reflectance_interfaces':_trace_table(reconstruction,_layer_windows(controls),controls)}


def _trace_table(section,fields,controls):
    output=[]
    for window in fields:
        points=_ridge_measurements(section,window,controls)
        original_spans=_observed_ranges(points,'observed_native_interface_optical_delay_mm')
        natives=[row['observed_native_interface_optical_delay_mm'] for row in points if row['observed_native_interface_optical_delay_mm'] is not None]
        output.append({'original_named_optical_interface':window.name,'original_laterally_measured_optical_spans_inclusive':original_spans,
                       'native_Aline_reflection_interface_observations':points,
                       'optical_interface_coverage_fraction':len(natives)/len(points),
                       'observed_minmax_interface_optical_delay_mm':[min(natives),max(natives)] if natives else None})
    return output


def interval_between_native_interfaces(case,controls):
    originals=trace_native_internal_reflectors(case,controls)['original_reflectance_interfaces']
    require(len(originals)>=2,'Select two physically observed layer interfaces for optical thickness inspection.')
    selected=ordered(controls.get('original_layer_pair_for_interval',[originals[0]['original_named_optical_interface'],
                                                                        originals[1]['original_named_optical_interface']]),
                     'Two named optical interfaces for the observed material interval',2,2)
    original_map={layer['original_named_optical_interface']:layer for layer in originals}
    require(selected[0] in original_map and selected[1] in original_map and selected[0]!=selected[1],
            'This camera original needs two distinct observed optical interfaces.')
    one=original_map[selected[0]]['native_Aline_reflection_interface_observations']
    two=original_map[selected[1]]['native_Aline_reflection_interface_observations']
    n=controls.get('independent_measured_material_group_index')
    if n is not None:
        n=finite(n,'Independent original homogeneous group refractive index',1.,4.5)
    lower=setting(controls,'minimum_physically_allowed_layer_interval_mm',.23,.00001,6.)
    upper=setting(controls,'maximum_physically_allowed_layer_interval_mm',.65,lower,10.)
    rows=[]
    for front,rear in zip(one,two):
        lead=front['observed_native_interface_optical_delay_mm']
        tail=rear['observed_native_interface_optical_delay_mm']
        optical=(tail-lead) if lead is not None and tail is not None and tail>lead else None
        physical=optical/n if n is not None and optical is not None else None
        judge=physical if n is not None else optical
        if judge is None:
            verdict='unobserved'
        elif lower<=judge<=upper:
            verdict='inside configured measured spacing'
        else:
            verdict='outside configured measured spacing'
        rows.append({'original_camera_Aline':front['original_camera_Aline'],'optical_oneway_interface_separation_mm':optical,
                     'physical_homogeneous_layer_spacing_mm':physical,'verdict':verdict})
    pass_count=sum(row['verdict']=='inside configured measured spacing' for row in rows)
    seen=sum(row['optical_oneway_interface_separation_mm'] is not None for row in rows)
    return {'original_identified_window_pair':selected,'independent_material_group_refractive_index_used':n,
            'actual_optical_interface_pair_measured_count':seen,'actual_optical_interface_pair_inside_criteria_count':pass_count,
            'only_observed_layer_pair_coverage_spans_inclusive':_observed_ranges(rows,'optical_oneway_interface_separation_mm'),
            'actual_native_layer_spacing_profile':rows}


def measured_lateral_optical_surface_slope(case,controls):
    interfaces=trace_native_internal_reflectors(case,controls)['original_reflectance_interfaces']
    index=whole(controls.get('original_interface_slope_window',0),'Original interface slope analysis choice',0,len(interfaces)-1)
    half=whole(controls.get('original_layer_trend_half_window_lines',4),'Actual adjacent camera support radius in lines',2,22)
    min_read=whole(controls.get('minimum_observed_layer_slope_sites',half+1),'Minimum original optical support needed for a trend',3,2*half+1)
    raw=interfaces[index]['native_Aline_reflection_interface_observations']
    require(len(raw)>=min_read,'Widen the true optical camera field for an independent interface trend.')
    rows=[]
    for i,row in enumerate(raw):
        physical_start=max(0,i-half)
        physical_stop=min(len(raw),i+half+1)
        interval=raw[physical_start:physical_stop]
        use=[entry for entry in interval if entry['observed_native_interface_optical_delay_mm'] is not None]
        station=row['original_camera_Aline']
        if row['observed_native_interface_optical_delay_mm'] is None or len(use)<min_read:
            rows.append({'original_camera_Aline':station,'measured_optical_Aline_slope':None,'physically_observed_site_count':len(use)})
            continue
        x=np.asarray([(item['original_camera_Aline']-station)*case.spacing_mm for item in use])
        y=np.asarray([item['observed_native_interface_optical_delay_mm'] for item in use])
        fit=np.polynomial.polynomial.polyfit(x,y,1)
        error=y-np.polynomial.polynomial.polyval(x,fit)
        rows.append({'original_camera_Aline':station,'measured_optical_Aline_slope':float(fit[1]),
                     'physically_observed_site_count':len(use),'original_local_optical_depth_fit_RMS_mm':float(np.sqrt(np.mean(error**2))),
                     'actual_material_camera_window_mm':[float(x[0]),float(x[-1])]})
    return {'physical_ridge_measured':interfaces[index]['original_named_optical_interface'],
            'meaning_of_trend':'measured optical path delay change per millimeter of physical stage travel',
            'native_interface_slope_observations':rows}


def plane_registered_section_comparison(first,second,controls):
    offset=whole(controls.get('declared_original_camera_lateral_offset_Aline',0),'Manually documented common frontal A-line displacement',-500,500)
    left=trace_native_internal_reflectors(first,controls)['original_reflectance_interfaces']
    right=trace_native_internal_reflectors(second,controls)['original_reflectance_interfaces']
    require(abs(first.spacing_mm-second.spacing_mm)<=.002*first.spacing_mm,'Use a common physical stage pitch to compare manually aligned camera sections.')
    right_by_id={item['original_named_optical_interface']:item for item in right}
    measures=[]
    for one in left:
        key=one['original_named_optical_interface']
        if key not in right_by_id:
            continue
        two=right_by_id[key]
        paired={}
        for value in two['native_Aline_reflection_interface_observations']:
            paired[value['original_camera_Aline']-offset]=value
        scans=[]
        for known in one['native_Aline_reflection_interface_observations']:
            original=known['original_camera_Aline']
            if original not in paired:
                continue
            current=paired[original]
            a=known['observed_native_interface_optical_delay_mm']
            b=current['observed_native_interface_optical_delay_mm']
            scans.append({'first_native_Aline':original,'second_native_Aline':current['original_camera_Aline'],
                          'optical_interface_position_first_mm':a,'optical_interface_position_second_mm':b,
                          'measured_ordinary_axial_position_change_mm':b-a if a is not None and b is not None else None})
        measures.append({'physical_interface_window':key,'same_frontal_walk_observations':scans})
    return {'first_exact_camera_acquisition_sha256':first.source.archive_sha,'second_exact_camera_acquisition_sha256':second.source.archive_sha,
            'manually_supplied_first_to_second_stage_station_offset_Aline':offset,'ordinary_registered_interface_position_changes':measures}
