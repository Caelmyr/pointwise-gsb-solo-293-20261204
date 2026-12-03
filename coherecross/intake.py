"""Document original spectral camera eligibility before committing archival storage."""

import numpy as np

from .archive import open_spectra
from .archive import native_camera_plane,read_record
from .schema import require,setting


def _row_wavelength_support(available,kind):
    missing=np.flatnonzero(~available)
    if not len(missing):
        return {'original_detector_effective_supported_bin_count':len(available),'largest_original_undetected_k_span_bins':0,
                'physical_channel':kind,'first_native_available_detector_column':0,'last_native_available_detector_column':len(available)-1}
    blocks=np.split(missing,np.flatnonzero(np.diff(missing)>1)+1)
    count=int(np.count_nonzero(available))
    valid=np.flatnonzero(available)
    return {'original_detector_effective_supported_bin_count':count,'largest_original_undetected_k_span_bins':max(len(block) for block in blocks),
            'physical_channel':kind,'first_native_available_detector_column':int(valid[0]) if count else None,
            'last_native_available_detector_column':int(valid[-1]) if count else None}


def _witness_quality(data):
    witness=read_record(data,witness=True)
    regions=[]
    for asset,label in witness.signatures.items():
        if asset.lower().endswith(('.png','.tiff','.tif')):
            frame=native_camera_plane(witness.asset(asset))
            info={'native_recorded_camera_geometry_px':list(frame.shape),'native_unsigned_word_bounds':[int(frame.min()),int(frame.max())]}
        elif asset.lower().endswith('.json'):
            content=witness.document(asset)
            info={'exact_independent_reference_original_fields':len(content)}
        else:
            info={'original_bytes':len(witness.members[asset])}
        regions.append({'original_independent_reference_member':asset,'native_optical_reference_member_sha256':label,**info})
    return {'original_archive_role':'witness','exact_unretained_optical_source_sha256':witness.archive_sha,
            'original_intake_reference_title':witness.title,'original_source_declared_simulation':witness.demonstration,
            'reopened_and_checked_original_witness_members':regions}


def _camera_quality(raw,controls):
    source=open_spectra(raw)
    good=setting(controls,'native_intake_original_camera_minimum_wavelength_support',.74,.1,1.)
    threshold=setting(controls,'native_intake_original_camera_clipping_fraction',.999,.80,1.)
    support=source.valid&(source.original_real<threshold*65535.)
    alternate=source.original_quadrature
    pair=support&(alternate<threshold*65535.) if alternate is not None else None
    direction=np.sign(source.wave_number[1]-source.wave_number[0])
    results=[]
    for index,use in enumerate(support):
        camera=_row_wavelength_support(use,'real')
        if pair is not None:
            quad=_row_wavelength_support(pair[index],'real and actual quadrature')
        else:
            quad=None
        results.append({'original_camera_Aline_index':index,'camera_real_spectral_support':camera,'independent_camera_quadrature_spectral_support':quad,
                        'actual_native_spectrum_camera_Aline_qualified_for_ordinary_transform':float(np.mean(use))>=good})
    present=sum(row['actual_native_spectrum_camera_Aline_qualified_for_ordinary_transform'] for row in results)
    spacing=float(np.mean(np.abs(np.diff(source.wave_number))))
    return {'original_archive_role':'camera','exact_unretained_optical_source_sha256':source.source.archive_sha,
            'original_intake_reference_title':source.source.title,'original_source_declared_simulation':source.source.demonstration,
            'actual_original_k_calibration_order':'increasing camera column' if direction>0 else 'decreasing camera column',
            'intake_nominal_mean_camera_wavenumber_pitch_rad_mm':spacing,'native_camera_qualified_original_Aline_count':present,
            'camera_members_before_retention':list(source.source.signatures),'native_camera_shape_before_retention':list(source.shape),
            'original_detector_support_over_native_spectral_members':results}


def inspected_original_before_storage(raw,role,controls):
    require(role in ('camera','witness'),'Specify whether the acquired original is a spectral camera or independent instrument witness.')
    if role=='camera':
        return _camera_quality(raw,controls)
    return _witness_quality(raw)
