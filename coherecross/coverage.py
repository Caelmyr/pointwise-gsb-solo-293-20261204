"""Inspect actual calibrated wavenumber sampling and selectable native optical evidence regions."""

from dataclasses import dataclass

import numpy as np

from .reconstruction import native_depth_section,processed_spectral_data
from .schema import finite,mapping,ordered,require,setting,whole


@dataclass(frozen=True)
class Region:
    x_first: int
    x_last: int
    depth_first: float
    depth_last: float


def _spectrum_spacing_readings(native,k_sites):
    raw=native.wave_number
    local=np.diff(raw)
    centered=(raw[1:]+raw[:-1])*.5
    measure=[]
    for one,two in k_sites:
        selected=(centered>=one)&(centered<=two)
        patch=local[selected]
        if len(patch)<2:
            continue
        observed=np.asarray(patch)
        median=float(np.median(observed))
        measure.append({'native_spectrometer_observed_k_band_rad_mm':[one,two],'original_adjacent_camera_wavenumber_step_minmax_rad_mm':[float(observed.min()),float(observed.max())],
                        'native_adjacent_original_k_spacing_median_rad_mm':median,
                        'original_k_sampling_spacing_range_fraction':float(np.ptp(observed)/max(1.e-12,median)),
                        'guarded_measured_local_unambiguous_one_way_delay_mm':float(np.pi/(2*np.max(observed))),
                        'number_of_actual_detector_k_neighbors':int(len(observed))})
    return measure


def calibrated_detector_sampling_regimes(case,controls):
    source=processed_spectral_data(case,controls)
    quantity=whole(controls.get('native_spectrometer_sampling_regime_count',8),'Original camera spectral calibration subdivisions',2,45)
    start,stop=source.wave_number[0],source.wave_number[-1]
    endpoints=np.linspace(start,stop,quantity+1)
    result=_spectrum_spacing_readings(source,list(zip(endpoints[:-1],endpoints[1:])))
    require(bool(result),'Use fewer wavelength regions to observe independently calibrated native detector neighbors.')
    coverage=np.mean(source.available,axis=0)
    actual=setting(controls,'original_spectrum_detector_sampling_known_column_threshold',.87,.05,1.)
    known=np.flatnonzero(coverage>=actual)
    return {'original_spectrometer_wavenumber_sampling_card_sha256':case.source.signatures[case.calibration_member],
            'actual_calibrated_native_camera_spectral_sampling_regimes':result,
            'physically_measured_native_camera_illuminated_spectral_bin_count':int(known.size),
            'selected_subset_of_the_original_detector_columns':list(source.indices),
            'maximum_guarded_full_camera_optical_depth_mm':min(row['guarded_measured_local_unambiguous_one_way_delay_mm'] for row in result),
            'original_measured_signed_optical_delay_side_available':source.signed}


def _read_optical_region(case,controls):
    source=mapping(controls.get('explicit_depth_section_region',{}),'Physically selected originally sampled optical image region')
    a,b=ordered(source.get('original_Aline_range_exclusive',[0,case.height]),'Retained optical region native A-lines',2,2)
    x0=whole(a,'First selected actual original A-line',0,case.height-1)
    x1=whole(b,'Last exclusive selected actual original A-line',x0+1,case.height)
    c,d=ordered(source.get('original_measured_depth_limits_mm',[.12,.61]),'Retained optical region calibrated optical depth',2,2)
    lo=finite(c,'First selected native optical path range in mm',-20.,20.)
    hi=finite(d,'Last selected native optical path range in mm',lo+.0001,20.)
    return Region(x0,x1,lo,hi)


def _observed_region(case,controls):
    region=_read_optical_region(case,controls)
    observed=native_depth_section(case,{**controls,'native_station_interval':[region.x_first,region.x_last]})
    depth=(observed.axes>=region.depth_first)&(observed.axes<=region.depth_last)
    require(depth.any(),'This selected optical section region contains no measured optical coordinate.')
    usable=np.broadcast_to(observed.support[:,None],(len(observed.support),int(depth.sum())))
    pixels=abs(observed.data[:,depth])
    return region,observed.axes[depth],pixels,usable


def measured_native_section_region_statistics(case,controls):
    region,axes,pixels,supported=_observed_region(case,controls)
    floor=setting(controls,'coherent_region_original_statistic_minimum_return',.013,.000001,.5)
    values=pixels[supported]
    positive=(pixels>=floor)&supported
    summary=[]
    for a,(vector,present,usable) in enumerate(zip(pixels,positive,supported),region.x_first):
        observed=vector[usable]
        summary.append({'actual_native_optical_region_Aline':a,'actual_camera_depth_bins_at_this_original_Aline':int(usable.sum()),
                        'original_camera_signal_above_region_floor_count':int(present.sum()),
                        'original_coherence_region_native_mean_measurement':float(np.mean(observed)) if observed.size else None,
                        'original_median_native_Aline_region':float(np.median(observed)) if observed.size else None,
                        'actual_native_camera_region_peak':float(np.max(observed)) if observed.size else None})
    return {'original_spectral_acquisition_sha256':case.source.archive_sha,'actual_camera_crop_original_station_interval':[region.x_first,region.x_last],
            'actual_camera_crop_sampled_optical_delay_interval_mm':[float(axes[0]),float(axes[-1])],
            'physically_observed_pixels_in_selected_optical_region':int(supported.sum()),
            'native_region_median_camera_optical_signal':float(np.median(values)) if values.size else None,
            'actual_measured_region_optical_quartiles':np.percentile(values,[10,25,50,75,90]).tolist() if values.size else [],
            'actual_native_optical_region_return_series':summary,'minimum_measured_optical_magnitude_for_native_region':floor}


def native_optical_region_depth_histogram(case,controls):
    region,axes,pixels,supported=_observed_region(case,controls)
    bins=whole(controls.get('native_optical_region_independent_delay_bin_count',24),'Number of reported optical depth intervals',3,96)
    require(len(axes)>=bins,'The chosen measured depth output needs fewer histogram bins for its actual optical delay sample density.')
    boundaries=np.linspace(axes[0],axes[-1],bins+1)
    expressed=[]
    for index,(one,two) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        mask=(axes>=one)&((axes<two) if index+1<bins else (axes<=two))
        if not mask.any():
            continue
        native=pixels[:,mask]
        observed=supported[:,mask]
        block=native[observed]
        expressed.append({'actual_optical_depth_bin_mm':[float(one),float(two)],'original_pixels_measured_inside_optical_depth_bin':int(block.size),
                          'native_qualified_original_reflectance_energy_sum':float(np.sum(block**2)) if block.size else None,
                          'measured_bin_optical_amplitude_upper_quartile':float(np.percentile(block,75.)) if block.size else None})
    return {'selected_original_Aline_count':region.x_last-region.x_first,'actual_native_optical_depth_histogram':expressed,
            'original_native_camera_lateral_station_pitch_mm':case.spacing_mm}


def compare_original_native_spectral_support(first,second,controls):
    original=processed_spectral_data(first,controls)
    reread=processed_spectral_data(second,controls)
    low=max(float(original.wave_number[0]),float(reread.wave_number[0]))
    high=min(float(original.wave_number[-1]),float(reread.wave_number[-1]))
    require(low<high,'The independent actual spectral cameras need an overlapping independently recorded optical band.')
    basic=whole(controls.get('original_common_k_regime_comparison_intervals',12),'Number of physically shared optical band support intervals',3,65)
    edges=np.linspace(low,high,basic+1)
    series=[]
    for one,two in zip(edges[:-1],edges[1:]):
        known_a=(original.wave_number>=one)&(original.wave_number<=two)
        known_b=(reread.wave_number>=one)&(reread.wave_number<=two)
        if not known_a.any() or not known_b.any():
            continue
        available=float(original.available[:,known_a].mean())
        after=float(reread.available[:,known_b].mean())
        series.append({'independently_calibrated_shared_detector_band_k_rad_mm':[float(one),float(two)],
                       'native_first_camera_effectively_observed_band_fraction':available,
                       'native_second_camera_effectively_observed_band_fraction':after,
                       'actual_camera_support_delta_fraction':after-available,
                       'independent_first_original_detectors_in_k_interval':int(known_a.sum()),'independent_second_original_detector_columns_in_k_interval':int(known_b.sum())})
    return {'actual_original_first_camera_spectral_source_sha256':first.source.archive_sha,'actual_original_second_camera_spectral_source_sha256':second.source.archive_sha,
            'common_physically_sampled_detector_wavenumber_support':series,'actual_common_original_spectral_calibration_k_limits_rad_mm':[low,high]}
