"""Compare native optical sub-band depth under calibrated source bandwidth and physical coverage."""

from dataclasses import dataclass

import numpy as np

from .axial import point_metrics
from .reconstruction import fit_layer_delays,native_depth_section
from .schema import as_id,finite,mapping,ordered,require,setting,whole


@dataclass(frozen=True)
class Band:
    name: str
    low: int
    high: int
    vacuum_nm: tuple
    unambiguous_delay: float
    spectral_width: float


def actual_source_wavelength_bands(case,controls):
    source=controls.get('original_selected_wavelength_bands')
    if source is None:
        limits=case.width
        source=[{'band_id':'lower-k','original_detector_columns':[0,int(.63*limits)]},
                {'band_id':'middle-k','original_detector_columns':[int(.17*limits),int(.83*limits)]},
                {'band_id':'higher-k','original_detector_columns':[int(.37*limits),limits]}]
    results=[]
    for entry in ordered(source,'Physically selected calibrated native detector bands',2,9):
        item=mapping(entry,'One original optical band')
        label=as_id(item.get('band_id'),'Selected actual optical detector band')
        require(label not in {band.name for band in results},'Each measured spectral detector band has a unique role.')
        one,two=ordered(item.get('original_detector_columns'),'Original first and exclusive last detector column',2,2)
        start=whole(one,'Original first native spectrum bin for current band',0,case.width-64)
        stop=whole(two,'Original exclusive endpoint spectral bin for band',start+64,case.width)
        k=case.wave_number[start:stop]
        wave=2*np.pi*1.e6/k
        max_step=float(np.max(np.abs(np.diff(k))))
        width=float(np.ptp(k))
        results.append(Band(label,start,stop,(float(wave.min()),float(wave.max())),float(np.pi/(2*max_step)),width))
    return results


def wavelength_band_inventory(case,controls):
    result=actual_source_wavelength_bands(case,controls)
    rows=[]
    for item in result:
        seen=case.valid[:,item.low:item.high]
        total=seen.shape[0]
        camera_bins=np.mean(seen,axis=1)
        ratio=setting(controls,'minimum_separately_observed_spectral_fraction',.74,.08,1.)
        counted=int(np.count_nonzero(camera_bins>=ratio))
        rows.append({'native_observed_band_id':item.name,'native_detector_bin_endpoints_exclusive':[item.low,item.high],
                     'physically_recorded_vacuum_wavelength_range_nm':list(item.vacuum_nm),
                     'true_wavenumber_interval_rad_per_mm':item.spectral_width,'guarded_unambiguous_optical_delay_range_mm':item.unambiguous_delay,
                     'native_camera_Aline_sites_with_adequate_band_coverage':counted,'native_camera_admitted_Aline_fraction':counted/total,
                     'original_physically_observed_band_fraction':float(np.mean(seen))})
    return {'native_camera_wavenumber_reference_sha256':case.source.signatures[case.calibration_member],
            'actual_camera_wavelength_support_by_band':rows}


def band_limited_axial_reference(case,controls):
    index=case.station(controls.get('original_band_reference_Aline',case.height//2))
    location=setting(controls,'independent_band_reference_axial_delay_mm',.193,-6.,6.)
    span=setting(controls,'native_band_reflector_search_mm',.018,.002,.1)
    min_snr=setting(controls,'minimum_native_band_standard_SNR',8.,1.,200.)
    extra=[]
    for item in actual_source_wavelength_bands(case,controls):
        stable=native_depth_section(case,{**controls,'spectrometer_native_bin_range':[item.low,item.high],
                                               'native_station_interval':[index,index+1],'optical_delay_visual_oversample':8})
        core={'native_optical_spectral_band_id':item.name,'measured_actual_band_reference_relative_wavelength_nm':list(item.vacuum_nm),
              'original_native_band_coverage_for_Aline_fraction':float(stable.measured_coverage[0])}
        if not stable.support[0] or abs(location)+span>item.unambiguous_delay:
            extra.append({**core,'original_axial_reflectance_band_qualification':'insufficient measured bandwidth, optical support or unambiguous depth',
                          'actual_band_optical_reflector_position_mm':None})
            continue
        recorded=point_metrics(stable.axes,abs(stable.data[0]),location,span,max(.06,span*1.8),min_snr,stable.signed_by_original_quadrature)
        extra.append({**core,'original_axial_reflectance_band_qualification':recorded['point_validation'],
                      'actual_band_optical_reflector_position_mm':recorded.get('actual_center_mm'),
                      'actual_band_axial_FWHM_mm':recorded.get('measured_optical_amplitude_FWHM_mm'),
                      'actual_band_point_position_reference_error_mm':recorded.get('independent_nominal_point_error_mm'),
                      'actual_native_spectral_band_SNR':recorded.get('coherent_signal_to_noise_ratio')})
    qualified=[item['actual_band_optical_reflector_position_mm'] for item in extra if item['actual_band_optical_reflector_position_mm'] is not None]
    return {'native_original_detector_band_Aline':index,'independently_printed_original_point_depth_mm':location,
            'original_spectral_band_point_observations':extra,'original_measured_cross_band_depth_spread_mm':float(np.ptp(qualified)) if len(qualified)>=2 else None}


def _material_band_witness(case,controls):
    asset=controls.get('actual_chromatic_material_reference_card','calibration/independent-chromatic-optical-material.json')
    doc=case.source.document(asset)
    interfaces=[]
    for entry in ordered(doc.get('original_material_sample_points'),'Independently documented optical material samples',1,64):
        item=mapping(entry,'Original inert coupon optical material entry')
        name=as_id(item.get('original_chromatic_coupon_id'),'Actual source coupon identity')
        index=case.station(item.get('original_sample_Aline'))
        thickness=finite(item.get('independent_material_gauge_thickness_mm'),'Independently measured physical coupon thickness in millimeters',.001,50.)
        accuracy=finite(item.get('independent_gauge_absolute_error_mm'),'Actual calibrated thickness gauge uncertainty in millimeters',0.,.6*thickness)
        interfaces.append({'id':name,'station':index,'thickness':thickness,'accuracy':accuracy})
    return interfaces,asset


def material_group_index_by_original_band(case,controls):
    originals,asset=_material_band_witness(case,controls)
    spectral=actual_source_wavelength_bands(case,controls)
    bounds=setting(controls,'independent_path_measurement_absolute_error_mm',.00057,.000001,.13)
    windows=ordered(controls.get('independently_selected_optical_layer_windows_mm',[[.14,.25],[.48,.74]]),
                    'Two independent optical material reflector windows',2,2)
    far=finite(ordered(windows[-1],'Recorded outer optical reflector window',2,2)[1],'Last optical reflector window in millimeters',-10.,10.)
    output=[]
    for item in originals:
        samples=[]
        for band in spectral:
            info={'original_spectral_detector_band_id':band.name,'actual_original_band_vacuum_wavelength_range_nm':list(band.vacuum_nm)}
            if far>band.unambiguous_delay:
                samples.append({**info,'physically_known_group_index_from_original':None,
                                'band_material_status':'deeper selected reflector exceeds guarded unambiguous depth'})
                continue
            readings=fit_layer_delays(case,item['station'],{**controls,'spectrometer_native_bin_range':[band.low,band.high]})
            source=readings['actual_optical_layer_interval_mm']
            if source is None:
                samples.append({**info,'physically_known_group_index_from_original':None,
                                'band_material_status':'insufficient originally acquired interface reflections'})
                continue
            low=max(0.,source-bounds)/(item['thickness']+item['accuracy'])
            high=(source+bounds)/(item['thickness']-item['accuracy'])
            samples.append({**info,'observed_optical_material_path_in_original_band_mm':source,
                            'physically_known_group_index_from_original':source/item['thickness'],
                            'actual_group_index_uncertainty_interval':[low,high],'band_material_status':'observed'})
        current=[point for point in samples if point['physically_known_group_index_from_original'] is not None]
        differences=[]
        for one,two in zip(current,current[1:]):
            l1,h1=one['actual_group_index_uncertainty_interval']
            l2,h2=two['actual_group_index_uncertainty_interval']
            if h1<l2 or h2<l1:
                differences.append([one['original_spectral_detector_band_id'],two['original_spectral_detector_band_id']])
        output.append({'original_independently_gauged_optical_material_coupon':item['id'],'native_camera_receipt_Aline':item['station'],
                        'independent_physical_thickness_reference_mm':item['thickness'],'measured_camera_band_group_indices':samples,
                        'physically_distinguishable_neighbor_optical_bands_from_bound':differences})
    return {'actual_native_chromatic_material_reference_sha256':case.source.signatures[asset],
            'original_physical_inert_material_band_index_measurements':output}
