"""Export native measurements with transparent coordinates and reopenable reading comparisons."""

import csv
from io import StringIO
import math

from .schema import canonical,require,setting,title_text


MAX_FIELDS=128
MAX_CSV_ROWS=650000

RASTER_MEASUREMENTS={
    'section':('measured_native_section_camera_delay_amplitude','measured_only_pixels','sampled_one_way_optical_delay_axis_mm',
               'first_original_Aline_index'),
    'detector-support':('coherent_camera_native_intensity_field','measured_only_pixels',None,None),
    'receiver':('original_measured_pupil_intensity','measured_only_pixels',None,None),
    'volume-en-face':('native_volume_projected_strength','measured_only_pixels','actual_original_projection_axis_y_in_spectral_stage_mm',
                      'actual_original_projection_axis_x_start_mm'),
    'repeat-compound':('compounded_native_amplitude_by_station_and_delay','measured_only_pixels','physical_optical_delay_axes_mm','first_material_stage_x_mm'),
    'repeat-disagreement':('actual_observed_repeat_variation_relative_to_signal','repeat_camera_evidence_mask','actual_observed_native_repeat_delay_axes_mm',
                           'first_original_repeat_material_x_mm')
}


def _csv_element(value):
    if value is None:
        return ''
    if isinstance(value,bool):
        return 'true' if value else 'false'
    if isinstance(value,(int,float)):
        return repr(value)
    if isinstance(value,(dict,list,tuple)):
        return canonical(value).decode()
    candidate=title_text(str(value),'Exported optical measurement label',1024)
    if candidate.startswith(('=','+','-','@')):
        return "'"+candidate
    return candidate


def _raster_rows(operation,data):
    matrix,mask,depth,initial=RASTER_MEASUREMENTS[operation]
    values=data[matrix]
    known=data[mask]
    scanned_label='original_Aline_station'
    axial_label='optical_depth_mm'
    if operation=='detector-support':
        axial_label='native_spectral_detector_column'
    if operation=='receiver':
        axial_label='native_receiver_angle_degrees'
    if operation=='volume-en-face':
        scanned_label='original_stage_x_mm'
        axial_label='original_stage_y_mm'
    if operation in ('repeat-compound','repeat-disagreement'):
        scanned_label='original_stage_x_mm'
    start=data[initial] if initial is not None else 0
    heights=data[depth] if depth is not None else list(range(len(values)))
    if operation=='receiver':
        heights=[row['actual_independent_aperture_angle_degrees'] for row in data['physical_angle_to_original_receiver_observations']]
    pitch=data.get('original_spectral_optical_projection_x_spacing_mm',data.get('actual_material_stage_camera_pitch_mm',1.))
    if scanned_label=='original_Aline_station':
        pitch=1
    require(len(values)==len(known)==len(heights),'The export raster lost its independent coordinate and support relationship.')
    require(sum(len(row) for row in values)<=MAX_CSV_ROWS,'Narrow the selected original optical raster to produce a portable CSV.',413)
    def rows():
        for row,values_row in enumerate(values):
            region=known[row]
            require(len(values_row)==len(region),'The optical raster original support does not match measured values.')
            for x,pixel in enumerate(values_row):
                observable=bool(region[x])
                yield (start+x*pitch,heights[row],observable,pixel if observable else None)
    return [scanned_label,axial_label,'original_camera_sample_physically_supported','native_measured_value'],rows()


def _measured_list_entry(data,preferred):
    if preferred:
        require(preferred in data and isinstance(data[preferred],list),'Choose an actual measured table available in this optical receipt.')
        return preferred,data[preferred]
    for name,value in data.items():
        if isinstance(value,list) and value and isinstance(value[0],dict):
            return name,value
    return None,None


def _regular_rows(data,preferred):
    key,observed=_measured_list_entry(data,preferred)
    if observed is None:
        names=['original_measurement_field','native_measured_value']
        return names,iter((name,value) for name,value in data.items())
    require(all(isinstance(item,dict) for item in observed),'The chosen optical receipt data needs compatible tabular row records.')
    names=list(dict.fromkeys(name for row in observed for name in row))
    require(len(names)<=MAX_FIELDS,'Choose an optical table with fewer independently measured columns.',413)
    return names,((row.get(key) for key in names) for row in observed)


def optical_measurement_csv(reading,preferred=None):
    source=reading['calculated']
    data=source['optical_observation']
    operation=source['measurement']
    if operation in RASTER_MEASUREMENTS and preferred is None:
        names,values=_raster_rows(operation,data)
    else:
        names,values=_regular_rows(data,preferred)
    result=StringIO(newline='')
    write=csv.writer(result,lineterminator='\r\n')
    write.writerow(['measurement_id','exact_camera_original_sha256',*names])
    serial=source['native_camera_original_sha256']
    for row in values:
        write.writerow([reading['id'],serial,*(_csv_element(item) for item in row)])
    return result.getvalue().encode('utf-8')


def _field_observations(first,second,tolerance,limit):
    work=[('',first,second)]
    seen=0
    different=0
    examples=[]
    difference_max=0.
    originals=0
    while work:
        path,one,two=work.pop()
        seen+=1
        require(seen<=3_000_000,'The reproducible measurement contains too many native fields for replay comparison.',413)
        mismatch=False
        if type(one)!=type(two):
            mismatch=True
        elif isinstance(one,dict):
            keys=list(set(one)|set(two))
            for name in sorted(keys,reverse=True):
                if name in one and name in two:
                    work.append((path+'/'+name,one[name],two[name]))
                else:
                    different+=1
                    if len(examples)<limit:
                        examples.append({'receipt_location':path+'/'+name,'reason':'native measurement field missing'})
        elif isinstance(one,list):
            if len(one)!=len(two):
                mismatch=True
            else:
                work.extend((f'{path}/{at}',one[at],two[at]) for at in range(len(one)-1,-1,-1))
        elif type(one) in (int,float):
            delta=abs(one-two)
            originals+=1
            difference_max=max(difference_max,delta)
            mismatch=not math.isclose(one,two,rel_tol=0.,abs_tol=tolerance)
        else:
            mismatch=one!=two
        if mismatch:
            different+=1
            if len(examples)<limit:
                examples.append({'receipt_location':path,'expected_type':type(one).__name__,'original_replay_type':type(two).__name__})
    return seen,different,difference_max,originals,examples


def verify_saved_optical_replay(ledger,identity,controls):
    archived=ledger.read(identity)
    current=archived['calculated']
    operation=current['measurement']
    primary=current['native_camera_ID']
    secondary=current['secondary_native_camera_ID']
    captured=current['original_measurement_settings']
    observed=ledger.calculate(primary,operation,captured,secondary)
    tolerance=setting(controls,'independent_optical_replay_comparison_number_tolerance',1.e-8,0.,.5)
    fields,differences,maximum,number,examples=_field_observations(current,observed,tolerance,35)
    return {'camera_native_original_reopened_sha256':observed['native_camera_original_sha256'],'checked_archived_optical_receipt_sha256':archived['sha256'],
            'actual_normal_operation_replayed':operation,'numeric_saved_field_absolute_tolerance':tolerance,
            'total_actual_optical_fields_recomputed':fields,'independently_recomputed_number_of_sensor_values':number,
            'native_replayed_largest_precise_numeric_difference':maximum,'exact_conserved_evidence_and_result_fields':differences==0,
            'actual_saved_optical_reading_replay_mismatch_count':differences,'first_native_reading_replay_mismatch_fields':examples}
