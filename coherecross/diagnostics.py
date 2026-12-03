"""Inspect measured raw detector defects, repeat photons, and wavelength channel stability."""

import numpy as np
from scipy.ndimage import find_objects,label,median_filter
from scipy.optimize import least_squares

from .archive import native_camera_plane
from .radiometry import _raw_reference_card
from .schema import finite,mapping,member_name,ordered,require,setting,whole


def _spot_components(mask,photo,station_offset=0,channel_offset=0):
    no,number=label(mask)
    require(number<=18000,'Narrow the native detector region to isolate the actual clipped or dark regions.',413)
    components=[]
    for index,hull in enumerate(find_objects(no),1):
        if hull is None:
            continue
        a,b=hull
        origin=no[a,b]==index
        values=photo[a,b][origin]
        if values.size==0:
            continue
        components.append({'observed_optical_defect_original_Aline_range_inclusive':[a.start+station_offset,a.stop+station_offset-1],
                           'actual_camera_original_spectral_column_range_inclusive':[b.start+channel_offset,b.stop+channel_offset-1],
                           'actual_measured_original_detector_component_pixels':int(values.size),
                           'actual_detector_component_intensity_median':float(np.median(values))})
    return sorted(components,key=lambda item:item['actual_measured_original_detector_component_pixels'],reverse=True)


def original_detector_defect_regions(case,controls):
    xi=ordered(controls.get('native_detector_original_spectral_columns',[0,case.width]),'Native spectral detector axis region',2,2)
    yi=ordered(controls.get('native_detector_original_Aline_stations',[0,case.height]),'Measured native A-line region',2,2)
    first=whole(xi[0],'First original native spectrum bin',0,case.width-1)
    last=whole(xi[1],'Exclusive last camera spectrum bin',first+1,case.width)
    low=whole(yi[0],'First measured native A-line',0,case.height-1)
    high=whole(yi[1],'Exclusive last measured native A-line',low+1,case.height)
    signal=case.original_real[low:high,first:last].astype(float)/65535.
    support=case.valid[low:high,first:last]
    floor=setting(controls,'camera_detector_absolute_darkness_fraction',.056,.0,.69)
    ceiling=setting(controls,'camera_detector_absolute_clipping_fraction',.995,.70,1.)
    filter_size=whole(controls.get('original_local_spectral_coordinate_defect_width',11),'Detector native original local candidate width',5,51)
    local=median_filter(signal,size=(1,filter_size),mode='nearest')
    residual_threshold=setting(controls,'maximum_local_spectral_column_residual_fraction',.19,.01,.93)
    maps={'dark':support&(signal<floor),'clipped':support&(signal>=ceiling),'missing':~support,
          'local detector outlier':support&(signal>=floor)&(signal<ceiling)&(np.abs(signal-local)>residual_threshold)}
    groups=[]
    for risk,flag in maps.items():
        parts=_spot_components(flag,signal,low,first)
        groups.append({'actual_native_camera_defect_class':risk,'number_of_native_detector_defect_pixels':int(flag.sum()),
                       'native_defect_camera_component_bounds':parts[:60]})
    return {'original_native_detector_region':[first,low,last,high],'native_detector_exact_original_member_sha256':case.source.signatures[case.real_member],
            'observed_detector_native_independent_components':groups,'original_detector_damage_analysis_thresholds':[floor,ceiling,residual_threshold]}


def _brightness_dark_normalized(sample,dark):
    correction=sample-dark[None,:]
    return np.median(correction,axis=0),1.4826*np.median(np.abs(correction-np.median(correction,axis=0)),axis=0)


def _spectral_detector_linearity(x,y,choices):
    if choices.sum()<3:
        return None
    x=x[choices]
    y=y[choices]
    columns=np.column_stack([x,x*x])
    fit=np.linalg.lstsq(columns,y,rcond=None)[0]
    guess=least_squares(lambda p:columns@p-y,fit,loss='soft_l1',f_scale=.009,max_nfev=90)
    if not guess.success:
        return None
    return guess.x


def independently_held_detector_linearity(case,controls):
    _card,dark_posts,levels=_raw_reference_card(case)
    dark=np.median(np.asarray([np.median(item[1],axis=0) for item in dark_posts]),axis=0)
    anchors=[]
    hold=[]
    for name,image,illumination,usage,clock in levels:
        measured,motion=_brightness_dark_normalized(image,dark)
        info={'member':name,'observation':measured,'native_read_noise':motion,'illumination':illumination,'recorded':clock}
        if usage=='gain-fit':
            anchors.append(info)
        else:
            hold.append(info)
    require(len(anchors)>=3 and len(hold)>=1,'Measure optical detector linearity using three true levels and one independent held optical reference.')
    acceptance=setting(controls,'maximum_original_detector_held_nonlinearity_fraction',.008,.00001,.3)
    range_=ordered(controls.get('native_linearity_spectral_sampling',[0,case.width,max(1,case.width//200)]),
                   'Original camera bins to inspect detector linearity',3,3)
    start=whole(range_[0],'First original native detector bin for linearity',0,case.width-1)
    stop=whole(range_[1],'Exclusive end original native detector bin',start+1,case.width)
    stride=whole(range_[2],'Actual native detector linearity sampling stride',1,case.width)
    require((stop-start)/stride<=520,'Use a physically meaningful detector sampling stride for the independent calibration.')
    x=np.array([item['illumination'] for item in anchors])
    table=[]
    for column in range(start,stop,stride):
        y=np.array([item['observation'][column] for item in anchors])
        valid=(y>.001)&((y+dark[column])<.99)
        calibrated=_spectral_detector_linearity(x,y,valid)
        if calibrated is None:
            table.append({'original_native_detector_column':column,'measured_quadratic_camera_nonlinearity':None,'camera_detector_calibrated_support':False})
            continue
        verifications=[]
        for item in hold:
            intensity=item['illumination']
            actual=float(item['observation'][column])
            fitted=float(np.dot([intensity,intensity**2],calibrated))
            residual=fitted-actual
            verifications.append({'held_source_name':item['member'],'held_actual_measured_detector_response':actual,
                                  'held_physical_response_model':fitted,'held_native_camera_residual_fraction':residual,
                                  'held_actual_original_detector_check_pass':abs(residual)<=acceptance})
        table.append({'original_native_detector_column':column,'native_linear_gain':float(calibrated[0]),
                      'measured_quadratic_camera_nonlinearity':float(calibrated[1]),'camera_detector_calibrated_support':True,
                      'actual_held_calibration_detector_readings':verifications})
    return {'native_original_detector_reference_file_shas':[case.source.signatures[item['member']] for item in anchors+hold],
            'reference_detector_linearity_across_native_camera_columns':table,'original_held_detector_linearity_residual_tolerance':acceptance}


def _native_reference_series(case,controls):
    asset=controls.get('native_calibration_frame_repetition_card','calibration/native-flat-repetition.json')
    document=case.source.document(asset)
    seen=set()
    result=[]
    for item in ordered(document.get('retained_native_camera_repeated_illuminations'),'Independently captured actual stable optical illumination originals',3,60):
        row=mapping(item,'Actual individual native flat-frame exposure')
        name=member_name(row.get('original_physical_detector_file'))
        require(name not in seen,'An optical repeated camera reference needs separately clocked original camera members.')
        seen.add(name)
        image=native_camera_plane(case.source.asset(name))
        require(image.shape[1]==case.width,'All optical repeat exposures must use native camera columns.')
        time=finite(row.get('original_independent_photometer_clock_ms'),'Original calibration frame clock in milliseconds',0.,1.e9)
        output=finite(row.get('independently_measured_photon_source_fraction'),'Original simultaneous photometer reading',.001,10.)
        result.append((name,image,time,output))
    return result,asset


def independent_native_optical_source_repeatability(case,controls):
    original,asset=_native_reference_series(case,controls)
    average=[]
    details=[]
    budget=setting(controls,'maximum_independent_normalized_lamp_rms_error',.028,.0001,.25)
    for path,image,timing,physical in original:
        values=image.astype(float)/65535.
        read=(np.median(values,axis=0)-case.dark_fraction)/physical
        valid=np.count_nonzero(values>=.995,axis=0)==0
        average.append(np.where(valid,read,np.nan))
        details.append({'original_photometer_and_detector_member':path,'original_monitor_clock_ms':timing,
                        'physical_original_brightness_fraction':physical,'actual_reliably_observed_camera_bins':int(valid.sum()),
                        'recorded_reference_original_optical_source_sha256':case.source.signatures[path]})
    exact=np.asarray(average)
    use=np.all(np.isfinite(exact),axis=0)
    require(int(use.sum())>=40,'The actual exposure sequence does not share a useful independent set of unsaturated camera bins.')
    stable=exact[:,use]
    median=np.median(stable,axis=0)
    deviation=np.sqrt(np.mean((stable-median)**2,axis=1))
    for row,rms in zip(details,deviation):
        row['actual_original_detector_Flat_normalized_optical_rms']=float(rms)
        row['independent_original_Flat_optical_source_reliable']=rms<=budget
    return {'independently_logged_native_optical_repeats_card_sha256':case.source.signatures[asset],
            'actual_original_flat_measured_reference_repetition':details,'actual_independent_lamp_rms_tolerance':budget,
            'optical_detector_bins_reliably_seen_over_entire_native_series':int(use.sum())}
