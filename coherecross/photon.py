"""Recover passive camera photon conversion and read-noise from independent flat pairs."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .archive import native_camera_plane
from .schema import as_id,finite,mapping,member_name,ordered,require,setting,whole


@dataclass(frozen=True)
class FlatPair:
    identity: str
    flux: float
    left: str
    right: str
    role: str


def _original_photon_calibration(case,controls):
    asset=controls.get('native_camera_photon_transfer_reference_card','calibration/native-photon-transfer-pairs.json')
    payload=case.source.document(asset)
    read=[]
    used=set()
    optical_identity=set()
    for one in ordered(payload.get('original_independently_measured_photon_pairs'),'Original separately acquired physical photon transfer exposure pairs',4,90):
        row=mapping(one,'Two independent flat detector exposures at matched real illumination')
        identity=as_id(row.get('native_independent_photon_pair_id'),'Original separate photon transfer pair')
        require(identity not in optical_identity,'Use every physical photon transfer reference pair once.')
        optical_identity.add(identity)
        a,b=ordered(row.get('separate_native_camera_flat_exposures'),'Two actual native optical camera brightness originals',2,2)
        first,second=member_name(a),member_name(b)
        require(first!=second and first not in used and second not in used,'Independent photon transfer exposures require two exact distinct captured original images.')
        used.update((first,second))
        intensity=finite(row.get('original_independently_monitored_source_flux'),'Measured original optical illumination brightness',0.,10.)
        role=row.get('original_pair_transfer_calibration_role')
        require(role in ('fit','held','dark'),'Use originally documented photon transfer fit, holdout or dark pairs.')
        read.append(FlatPair(identity,intensity,first,second,role))
    return read,asset


def _photon_camera_band(case,controls):
    a,b=ordered(controls.get('original_photon_transfer_camera_band',[0,case.width]),'Actual photon noise detector spectral band',2,2)
    first=whole(a,'First original detector photon-band column',0,case.width-16)
    last=whole(b,'Last exclusive original detector photon-band column',first+16,case.width)
    return first,last


def _observed_flat_pair(case,controls,entry,band):
    left=native_camera_plane(case.source.asset(entry.left))
    right=native_camera_plane(case.source.asset(entry.right),left.shape)
    require(left.shape[1]==case.width,'Photon-transfer originals must represent the same physically calibrated camera detector columns.')
    x0,x1=band
    a=left[:,x0:x1].astype(float)
    b=right[:,x0:x1].astype(float)
    max_code=setting(controls,'photon_transfer_reliable_max_native_word',64950.,30000.,65535.)
    usable=(a<max_code)&(b<max_code)
    require(int(usable.sum())>=80,'Both optical photon-transfer originals need enough common nonclipped actual pixels.')
    common=(a+b)*.5
    event=(a-b)
    common_mean=float(np.mean(common[usable]))
    location_mean=np.divide((event*usable).sum(axis=0),usable.sum(axis=0),out=np.zeros(usable.shape[1]),where=usable.sum(axis=0)>0)
    clean=event-location_mean[None,:]
    variance=float(np.sum((clean[usable])**2)/(2*max(1,usable.sum()-np.count_nonzero(usable.any(axis=0)))))
    brightness=float(np.std(common[usable]))
    return {'camera_original_transfer_pair_id':entry.identity,'independent_photon_monitor_flux':entry.flux,'optical_camera_pair_reference_role':entry.role,
            'original_first_optical_sensor_sha256':case.source.signatures[entry.left],'original_second_optical_sensor_sha256':case.source.signatures[entry.right],
            'real_matched_native_camera_sample_count':int(usable.sum()),'original_native_camera_measured_DC_words':common_mean,
            'actual_paired_original_native_noise_variance_words_squared':variance,'native_spatial_DC_spread_in_original_pair_words':brightness}


def native_detector_photon_pair_chart(case,controls):
    sources,asset=_original_photon_calibration(case,controls)
    band=_photon_camera_band(case,controls)
    measured=[_observed_flat_pair(case,controls,item,band) for item in sources]
    return {'original_native_photon_camera_reference_index_sha256':case.source.signatures[asset],'original_native_spectral_reference_detector_band_columns':list(band),
            'physically_observed_original_photon_transfer_pairs':measured}


def _fit_gain(illumination,variance):
    require(np.ptp(illumination)>50.,'Original photon transfer requires different detector exposures, rather than overlapping brightness levels.')
    weights=np.maximum(variance,np.max(variance)*.025)
    matrix=np.column_stack([np.ones(len(illumination)),illumination])
    guess=np.maximum(1.e-9,np.linalg.lstsq(matrix,variance,rcond=None)[0])
    result=least_squares(lambda p:(matrix@p-variance)/weights,guess,bounds=(0.,np.inf),loss='soft_l1',f_scale=.10,max_nfev=190)
    require(result.success and result.x[1]>1.e-8,'Original camera photon and read noise observations cannot resolve a stable gain.')
    return float(result.x[0]),float(result.x[1])


def physical_native_camera_photon_conversion(case,controls):
    original=native_detector_photon_pair_chart(case,controls)
    levels=original['physically_observed_original_photon_transfer_pairs']
    darks=[row for row in levels if row['optical_camera_pair_reference_role']=='dark']
    anchors=[row for row in levels if row['optical_camera_pair_reference_role']=='fit']
    held=[row for row in levels if row['optical_camera_pair_reference_role']=='held']
    require(len(anchors)>=3 and bool(held) and bool(darks),'Optical photon transfer needs dark, fit and independently held exposure pairs.')
    zero=float(np.median([item['original_native_camera_measured_DC_words'] for item in darks]))
    DC=np.asarray([item['original_native_camera_measured_DC_words']-zero for item in anchors])
    noise=np.asarray([item['actual_paired_original_native_noise_variance_words_squared'] for item in anchors])
    require(np.all(DC>0.) and np.all(noise>0.),'Original illuminated camera transfer calibration must exceed original dark signal.')
    offset,conversion=_fit_gain(DC,noise)
    low,high=float(np.min(DC)),float(np.max(DC))
    tolerance=setting(controls,'maximum_held_native_photon_transfer_relative_variance_error',.18,.001,.8)
    outcomes=[]
    for row in held:
        read=row['original_native_camera_measured_DC_words']-zero
        variance=row['actual_paired_original_native_noise_variance_words_squared']
        in_range=low<=read<=high
        expected=offset+conversion*read if in_range else None
        error=abs(variance-expected)/max(variance,1.e-8) if in_range else None
        outcomes.append({'actual_held_optical_detector_pair':row['camera_original_transfer_pair_id'],'measured_native_held_detector_variance':variance,
                         'original_fitted_photon_transfer_variance':expected,'physical_held_native_optical_variance_relative_error':error,
                         'held_original_camera_photon_noise_qualification':error is not None and error<=tolerance})
    return {'independently_recaptured_camera_photon_transfer_card_sha256':original['original_native_photon_camera_reference_index_sha256'],
            'estimated_photoelectrons_per_native_detector_word':1./conversion,'original_instrument_model_read_noise_native_words':float(np.sqrt(offset)),
            'measured_dark_detector_median_words':zero,'measured_independent_photon_fit_scope_native_digital_units':[low,high],
            'independently_held_detector_photon_transfer_observations':outcomes}
