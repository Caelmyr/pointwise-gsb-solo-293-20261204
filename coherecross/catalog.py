"""Normal workbench operations and their actual camera or instrument prerequisites."""

from dataclasses import dataclass

from .acquisition import held_axial_motion_calibration,stage_encoder_receipt,time_series_optical_stationarity
from .analyzer import independent_held_polarization_channel_transfer,measured_optical_analyzer_reference_inputs
from .attenuation import depth_compensated_reflectance,material_optical_transmission_budget,measured_material_attenuation_trend
from .axial import compare_measured_spectral_windows,independent_axial_resolution,original_depth_sensitivity,separated_axial_candidates
from .bands import band_limited_axial_reference,material_group_index_by_original_band,wavelength_band_inventory
from .coverage import calibrated_detector_sampling_regimes,compare_original_native_spectral_support,measured_native_section_region_statistics,native_optical_region_depth_histogram
from .diagnostics import independent_native_optical_source_repeatability,independently_held_detector_linearity,original_detector_defect_regions
from .ensemble import measured_repeated_section_stack,original_repeated_section_inventory,repeated_optical_image_disagreement
from .focus import held_original_focus_response,independently_observed_original_focus_sweep,measured_focus_depth_stability
from .lateral import compare_original_lateral_objectives,lateral_edge_spread_response,measured_lateral_line_pair_contrast
from .layer_maps import interval_between_native_interfaces,measured_lateral_optical_surface_slope,plane_registered_section_comparison,trace_native_internal_reflectors
from .phase import corrected_held_ordinary_depth_compare,independently_observed_dispersion,verify_independent_phase_transfer
from .physical import layer_delay_with_known_material_index,measured_aperture_witness,measured_instrument_delay_repeats,native_hardware_capture_gate,ordinary_angle_dependent_layer_depth
from .photon import native_detector_photon_pair_chart,physical_native_camera_photon_conversion
from .polarization import depth_resolved_native_polarization,material_polarized_retardance_between_native_interfaces
from .precision import compare_reference_mirror_axial_response,measured_dimensional_step_standard,verify_native_axial_scale
from .quadrature import independently_observed_quadrature_channel_balance,measured_signed_mirror_suppression,original_phase_exposure_times
from .qualification import native_en_face_zone_qualification,ordinary_single_view_layer_verification
from .radiometry import actual_native_detector_word,camera_spectral_support_worksheet,fitted_original_wavenumber_grid,independent_native_spectral_dark,independent_sensor_camera_gain,independently_measured_wavenumber_peaks
from .registration import compare_held_surface_ruler_readings,exact_original_front_ruler_readings,held_front_ruler_stage_scale
from .reconstruction import measured_named_layer_delays,spectral_Aline,spectral_section_display
from .schema import as_id,mapping,require
from .stray import observed_native_reference_path_ghosts,supported_reference_path_stability
from .volume import measured_volume_projection_islands,native_volume_cross_section_y,original_en_face_optical_projection,spatial_interface_plane_from_measured_volume,volume_capture_inventory


@dataclass(frozen=True)
class Operation:
    display: str
    group: str
    run: object
    second: str | None=None
    required: tuple=()
    required_card: str | None=None


OPERATIONS={
    'section':Operation('Depth section','Section',spectral_section_display),
    'aline':Operation('A-line profile','Section',spectral_Aline),
    'native-word':Operation('Camera word','Detector',actual_native_detector_word),
    'detector-support':Operation('Detector coverage','Detector',camera_spectral_support_worksheet),
    'detector-defects':Operation('Native detector defects','Detector',original_detector_defect_regions),
    'detector-sampling':Operation('Calibrated wavenumber sampling','Detector',calibrated_detector_sampling_regimes),
    'detector-shared':Operation('Compare shared camera spectral support','Detector',compare_original_native_spectral_support,'camera'),
    'reflectors':Operation('Two interface delays','Section',measured_named_layer_delays),
    'candidates':Operation('Axial candidate peaks','Section',separated_axial_candidates),
    'ridge':Operation('Interface tracks','Section',trace_native_internal_reflectors),
    'spacing':Operation('Layer spacing map','Section',interval_between_native_interfaces),
    'ridge-slope':Operation('Interface slope','Section',measured_lateral_optical_surface_slope),
    'region-statistics':Operation('Optical section region statistics','Section',measured_native_section_region_statistics),
    'region-histogram':Operation('Optical return by depth interval','Section',native_optical_region_depth_histogram),
    'frontal-compare':Operation('Compare registered sections','Material',plane_registered_section_comparison,'camera'),
    'material-index':Operation('Layer with known index','Material',layer_delay_with_known_material_index),
    'material-angle':Operation('Normal and tilted thickness','Material',ordinary_angle_dependent_layer_depth,'camera'),
    'receiver':Operation('Receiver aperture','Material',measured_aperture_witness,required=('calibration/physical-receiver-aperture-photo.png',)),
    'stage-gate':Operation('Stage timing','Material',native_hardware_capture_gate,required=('calibration/recorded-angle-actuator-contact-state.json',)),
    'delay-repeat':Operation('Repeat delay check','Calibration',measured_instrument_delay_repeats,required=('actual-independent-delay-meter/wavenumber-original.json',)),
    'dark':Operation('Independent dark exposures','Detector',independent_native_spectral_dark,required_card='physically_captured_optical_reference_card'),
    'gain':Operation('Measured detector gain','Detector',independent_sensor_camera_gain,required_card='physically_captured_optical_reference_card'),
    'wavelength-lines':Operation('Read reference wavelength lines','Detector',independently_measured_wavenumber_peaks,required_card='original_camera_physical_k_reference_lines'),
    'wavenumber-fit':Operation('Calibrate detector k-grid','Detector',fitted_original_wavenumber_grid,required_card='original_camera_physical_k_reference_lines'),
    'detector-linearity':Operation('Held detector linearity','Detector',independently_held_detector_linearity,required_card='physically_captured_optical_reference_card'),
    'photon-pairs':Operation('Independent photon exposure pairs','Detector',native_detector_photon_pair_chart,required=('calibration/native-photon-transfer-pairs.json',)),
    'photon-calibration':Operation('Photon conversion and read noise','Detector',physical_native_camera_photon_conversion,required=('calibration/native-photon-transfer-pairs.json',)),
    'lamp-repeat':Operation('Lamp reference repeatability','Detector',independent_native_optical_source_repeatability,required=('calibration/native-flat-repetition.json',)),
    'band-support':Operation('Actual wavelength bands','Calibration',wavelength_band_inventory),
    'band-axial':Operation('Wavelength band axial response','Calibration',band_limited_axial_reference),
    'material-chromatic':Operation('Material band group index','Calibration',material_group_index_by_original_band,required=('calibration/independent-chromatic-optical-material.json',)),
    'axial-resolution':Operation('Point-spread width','Calibration',independent_axial_resolution,required=('calibration/independent-axial-standard-positions.json',)),
    'spectral-window':Operation('Compare spectral windows','Calibration',compare_measured_spectral_windows,required=('calibration/independent-axial-standard-positions.json',)),
    'sensitivity':Operation('Axial sensitivity','Calibration',original_depth_sensitivity,required=('calibration/independent-axial-standard-positions.json',)),
    'step-measure':Operation('Independent step height check','Calibration',measured_dimensional_step_standard,required=('calibration/actual-native-step-reference.json',)),
    'step-calibration':Operation('Calibrate axial distance','Calibration',verify_native_axial_scale,required=('calibration/actual-native-step-reference.json',)),
    'step-mirror-repeat':Operation('Compare mirror sessions','Calibration',compare_reference_mirror_axial_response,'camera',required=('calibration/independent-axial-standard-positions.json',)),
    'ruler-camera':Operation('Read original surface ruler','Calibration',exact_original_front_ruler_readings,required=('calibration/native-stage-ruler-reference.json',)),
    'ruler-calibration':Operation('Held surface ruler calibration','Calibration',held_front_ruler_stage_scale,required=('calibration/native-stage-ruler-reference.json',)),
    'ruler-compare':Operation('Compare photographed surface rulers','Calibration',compare_held_surface_ruler_readings,'camera',required=('calibration/native-stage-ruler-reference.json',)),
    'focus-sweep':Operation('Independent lens focus sweep','Calibration',independently_observed_original_focus_sweep,required=('calibration/independent-passive-focus-sweep.json',)),
    'focus-hold':Operation('Held optical focus response','Calibration',held_original_focus_response,required=('calibration/independent-passive-focus-sweep.json',)),
    'focus-depth':Operation('Depth stability across focus','Calibration',measured_focus_depth_stability,required=('calibration/independent-passive-focus-sweep.json',)),
    'lateral-edge':Operation('Lateral optical edge width','Calibration',lateral_edge_spread_response,required=('calibration/native-optical-lateral-targets.json',)),
    'line-contrast':Operation('Lateral optical line contrast','Calibration',measured_lateral_line_pair_contrast,required=('calibration/native-optical-lateral-targets.json',)),
    'objective-compare':Operation('Compare lateral objective response','Calibration',compare_original_lateral_objectives,'camera',required=('calibration/native-optical-lateral-targets.json',)),
    'stage-encoder':Operation('Independent camera encoder timeline','Calibration',stage_encoder_receipt,required=('calibration/independent-section-camera-timing.json',)),
    'timed-stationarity':Operation('Clocked depth stability','Calibration',time_series_optical_stationarity,required=('calibration/independent-section-camera-timing.json',)),
    'motion-hold':Operation('Held reference under stage motion','Calibration',held_axial_motion_calibration,required=('calibration/independent-section-camera-timing.json',)),
    'return-strength':Operation('Depth calibrated reflectance','Material',depth_compensated_reflectance,required=('calibration/independent-attenuation-reference.json',)),
    'attenuation':Operation('Material attenuation versus depth','Material',measured_material_attenuation_trend,required=('calibration/independent-attenuation-reference.json',)),
    'transmission':Operation('Transmission qualification','Material',material_optical_transmission_budget,required=('calibration/independent-attenuation-reference.json',)),
    'polarization':Operation('Depth-resolved polarization','Phase',depth_resolved_native_polarization,required=('calibration/independent-polarization-channel-reference.json',)),
    'polarized-layers':Operation('Compare layer polarization','Phase',material_polarized_retardance_between_native_interfaces,required=('calibration/independent-polarization-channel-reference.json',)),
    'analyzer-originals':Operation('Read polarization standards','Phase',measured_optical_analyzer_reference_inputs,required=('calibration/native-polarization-analyzer-standards.json',)),
    'analyzer-held':Operation('Held analyzer transfer','Phase',independent_held_polarization_channel_transfer,required=('calibration/native-polarization-analyzer-standards.json',)),
    'dispersion-fit':Operation('Read mirror dispersion','Phase',independently_observed_dispersion,required=('calibration/independent-complex-phase-mirrors.json',)),
    'dispersion-hold':Operation('Check dispersion on held mirrors','Phase',verify_independent_phase_transfer,required=('calibration/independent-complex-phase-mirrors.json',)),
    'dispersion-correction':Operation('Recorded phase correction','Phase',corrected_held_ordinary_depth_compare),
    'quadrature-balance':Operation('Independent phase-arm balance','Phase',independently_observed_quadrature_channel_balance,required=('calibration/native-quadrature-arm-reference.json',)),
    'signed-mirror':Operation('Signed depth mirror rejection','Phase',measured_signed_mirror_suppression,required=('calibration/native-quadrature-arm-reference.json',)),
    'phase-clock':Operation('Camera exposure clock','Phase',original_phase_exposure_times,required=('calibration/independent-phase-exposure-clock.png',)),
    'blocked-ghosts':Operation('Blocked-path ghost reflections','Phase',observed_native_reference_path_ghosts,required=('calibration/native-blocked-path-reflections.json',)),
    'ghost-stability':Operation('Blocked-path ghost stability','Phase',supported_reference_path_stability,required=('calibration/native-blocked-path-reflections.json',)),
    'volume-inventory':Operation('Measured volume sections','Volume',volume_capture_inventory,required=('calibration/parallel-optical-sections.json',)),
    'volume-en-face':Operation('En face depth slab','Volume',original_en_face_optical_projection,required=('calibration/parallel-optical-sections.json',)),
    'volume-cross':Operation('Cross-volume profile','Volume',native_volume_cross_section_y,required=('calibration/parallel-optical-sections.json',)),
    'volume-plane':Operation('Interface plane metrology','Volume',spatial_interface_plane_from_measured_volume,required=('calibration/parallel-optical-sections.json',)),
    'volume-islands':Operation('Observed projected features','Volume',measured_volume_projection_islands,required=('calibration/parallel-optical-sections.json',)),
    'volume-zones':Operation('Qualify measured slab zones','Volume',native_en_face_zone_qualification,required=('calibration/optical-section-inspection-zones.json',)),
    'qualified-single-view':Operation('Qualify same-index layer zones','Material',ordinary_single_view_layer_verification,required=('calibration/native-material-layer-tolerances.json',)),
    'repeat-inventory':Operation('Repeated original sections','Volume',original_repeated_section_inventory,required=('calibration/repeated-optical-sections.json',)),
    'repeat-compound':Operation('Measured section compounding','Volume',measured_repeated_section_stack,required=('calibration/repeated-optical-sections.json',)),
    'repeat-disagreement':Operation('Section repeat disagreement','Volume',repeated_optical_image_disagreement,required=('calibration/repeated-optical-sections.json',))
}


def checked_operation(value):
    name=as_id(value,'Optical measurement operation')
    require(name in OPERATIONS,'Choose a calibrated optical measurement available in this workbench.',404)
    return OPERATIONS[name]


def availability(case,name,descriptor):
    if name=='dispersion-correction' and (case.phase_shift is None or case.original_quadrature is None):
        return False
    if not all(path in case.source.members for path in descriptor.required):
        return False
    return descriptor.required_card is None or descriptor.required_card in case.source.manifest


def operation_menu(case):
    return [{'operation':name,'label':operation.display,'group':operation.group,'optional_second_original_kind':operation.second,
             'available_in_original':availability(case,name,operation)} for name,operation in OPERATIONS.items()]


def calculated(case,name,controls,secondary=None):
    operation=checked_operation(name)
    settings=mapping(controls,'Independently recorded optical measurement settings')
    require(operation.second==(None if secondary is None else 'camera'),'This optical operation requires the indicated independent original role.')
    if secondary is not None:
        require(case.source.key!=secondary.source.key,'Select a distinct acquired camera original for optical comparison.')
        outcome=operation.run(case,secondary,settings)
    else:
        outcome=operation.run(case,settings)
    return {'measurement':name,'measurement_label':operation.display,'native_camera_ID':case.source.key,
            'native_camera_original_sha256':case.source.archive_sha,
            'secondary_native_camera_ID':secondary.source.key if secondary is not None else None,
            'secondary_native_camera_sha256':secondary.source.archive_sha if secondary is not None else None,
            'explicitly_simulated_camera_original':case.source.demonstration,'original_measurement_settings':settings,
            'optical_observation':outcome}
