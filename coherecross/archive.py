"""Reopen finite native camera spectral observations and keep actual optical original identities."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile,ZipFile

import numpy as np
from PIL import Image,UnidentifiedImageError

from .schema import MAX_COMPRESSED,MAX_FRAME_BYTES,MAX_OPTICAL_EXPANSION,MAX_SENSOR_SIDE,MAX_SOLVER_PIXELS,CoherenceError,as_id,as_sha,checksum,finite,mapping,member_name,ordered,parse_json,require,title_text,whole

HEADER='coherence-original.json'
MATERIAL='coherescan-sd-oct-v1'
DISPERSION='coherescan-native-known-dispersion-v1'
AXIAL='coherescan-native-axial-repeat-v1'
WITNESS='coherecross-independent-original-v1'
ALIASES={
    MATERIAL:('spectrometer/native-scan-real.png','spectrometer/native-scan-quadrature.png','calibration/original-wavenumber-sampling.json'),
    DISPERSION:('spectrometer/actual-dispersive-real.png','spectrometer/actual-dispersive-quad.png','calibration/actual_wavenumber_and_compensation.json'),
    AXIAL:('actual-independent-delay-meter/calibration-original-spectrogram.png',None,'actual-independent-delay-meter/wavenumber-original.json')
}


@dataclass(frozen=True)
class SpectralRecord:
    key: str
    archive_sha: str
    title: str
    kind: str
    manifest: dict
    members: dict
    signatures: dict

    @property
    def demonstration(self):
        return self.manifest.get('software_simulated_original') is True

    def asset(self,key):
        item=member_name(key)
        require(item in self.members,'This original camera file is absent from the retained optical archive.',404)
        return self.members[item]

    def document(self,key):
        return mapping(parse_json(self.asset(key),'Original optical calibration reference'),'Original optical calibration record')


@dataclass(frozen=True)
class NativeSpectra:
    source: SpectralRecord
    real_member: str
    quadrature_member: str | None
    calibration_member: str
    coverage_member: str | None
    original_real: np.ndarray
    original_quadrature: np.ndarray | None
    valid: np.ndarray
    wave_number: np.ndarray
    photon_gain: np.ndarray
    phase_shift: np.ndarray | None
    dark_fraction: float
    raw_baseline: float | None
    spacing_mm: float
    encoded_name: str

    @property
    def height(self):
        return self.original_real.shape[0]

    @property
    def width(self):
        return self.original_real.shape[1]

    @property
    def shape(self):
        return self.original_real.shape

    def station(self,address):
        return whole(address,'Native measured A-line station',0,self.height-1)

    def sites(self):
        tested=mapping(self.source.manifest.get('lateral_optical_sample_sites',{}),'Original reported layer stations')
        return {as_id(name,'Physically measured optical site'):self.station(native) for name,native in tested.items()}

    def summary(self):
        return {'native_optical_original_identity':self.source.key,'actual_detector_archive_sha256':self.source.archive_sha,'title':self.source.title,
                'acquisition_type':self.source.kind,'simulated_original':self.source.demonstration,'physical_camera_geometry':list(self.shape),
                'physical_station_pitch_mm':self.spacing_mm,'original_measured_k_bounds_rad_mm':[float(np.min(self.wave_number)),float(np.max(self.wave_number))],
                'native_spectral_detector_real_image':self.real_member,'native_spectral_detector_quadrature_image':self.quadrature_member,'original_availability_image':self.coverage_member,
                'original_known_material_sample_sites':self.sites(),'original_spectral_frame_measured':self.encoded_name,'all_original_camera_reference_members':list(self.source.members)}


def checked_zip(blob,bound=MAX_COMPRESSED):
    require(isinstance(blob,bytes) and 0<len(blob)<=bound,'The compressed spectral camera original exceeds its measured-input limit.',413)
    try:
        return ZipFile(BytesIO(blob))
    except (BadZipFile,OSError) as failure:
        raise CoherenceError('The camera and reference package is not a readable original ZIP.') from failure


def zip_entries(reader,allowed=MAX_OPTICAL_EXPANSION,cap=3000,individual=MAX_FRAME_BYTES):
    require(len(reader.infolist())<=cap,'The original spectral archive contains too many camera assets.',413)
    members={}
    expansion=0
    for item in reader.infolist():
        if item.is_dir():
            continue
        name=member_name(item.filename)
        require(name not in members and not item.flag_bits&1,'The raw optical archive has duplicated or encrypted members.')
        expansion+=item.file_size
        require(item.file_size<=individual and expansion<=allowed,'The expanded raw optical evidence exceeds its storage limit.',413)
        members[name]=item
    return members


def stored_bytes(reader,members,name):
    require(name in members,f'The original archive does not include {name}.')
    try:
        return reader.read(members[name])
    except (BadZipFile,OSError,NotImplementedError,RuntimeError) as failure:
        raise CoherenceError(f'The original optical asset {name} cannot be reopened.') from failure


def native_camera_plane(raw,shape=None,coverage=False):
    try:
        with Image.open(BytesIO(raw)) as image:
            require(image.format in ('PNG','TIFF') and getattr(image,'n_frames',1)==1,'Supply one original single-plane PNG or TIFF camera exposure.')
            w,h=image.size
            require(1<=w<=MAX_SENSOR_SIDE and 1<=h<=MAX_SENSOR_SIDE and w*h<=MAX_SOLVER_PIXELS,'The original spectral sensor raster is too large.',413)
            if shape is not None:
                require((h,w)==shape,'This original camera member does not match the measured spectral dimensions.')
            values=np.asarray(image)
    except (UnidentifiedImageError,OSError) as failure:
        raise CoherenceError('The spectral sensor camera original cannot be decoded.') from failure
    require(values.ndim==2 and values.dtype.kind in 'bui','Each spectral original must have one measured detector plane.')
    if coverage:
        require(np.all(np.isin(values,[0,1,255,65535])),'Actual spectral coverage masks must identify measured or missing optical camera samples.')
        plane=values.astype(bool)
    else:
        require(values.dtype.itemsize>=2 and np.min(values)>=0 and np.max(values)<=65535,'The native optical sensor original must preserve unsigned 16-bit camera readings.')
        plane=values.astype(np.uint16)
    plane.setflags(write=False)
    return plane


def original_quadrature_plane(source,real_member,quad_member,reference):
    if quad_member is None:
        return None
    require(quad_member!=real_member,'A signed optical depth requires a separately acquired native quadrature file.')
    real_signature=source.signatures.get(real_member)
    quad_signature=source.signatures.get(quad_member)
    require(real_signature is not None and quad_signature is not None,'A named real or quadrature camera exposure is missing from the acquired original.')
    require(real_signature!=quad_signature,'The independent quadrature plane duplicates the original real camera bytes.')
    native=native_camera_plane(source.asset(quad_member),reference.shape)
    require(not np.array_equal(native,reference),'The independent quadrature raster duplicates the original native real sensor readings.')
    return native


def read_record(raw,witness=False):
    mark=checksum(raw)
    with checked_zip(raw) as archive:
        names=zip_entries(archive)
        header=mapping(parse_json(stored_bytes(archive,names,HEADER),'Native spectrum acquisition manifest'),'Actual optical acquisition manifest')
        kind=header.get('format')
        if witness:
            require(kind==WITNESS or kind is None and isinstance(header.get('fixture'),str),'Choose an independently captured optical reference archive.')
        else:
            require(kind in ALIASES,'This camera archive has an unsupported wavelength-depth acquisition format.')
        seen=mapping(header.get('inventoried_actual_file_sha256'),'SHA-256 byte inventory of acquired optical originals')
        check={member_name(path):as_sha(digest) for path,digest in seen.items()}
        require(set(check)|{HEADER}==set(names) and HEADER not in check,'The original camera archive contains files outside the recorded byte inventory.')
        internal={key:stored_bytes(archive,names,key) for key in check}
        require(all(checksum(item)==check[key] for key,item in internal.items()),'An originally acquired optical file fails its exact SHA-256.',409)
    label=title_text(header.get('title',header.get('case','Original optical spectral scan')),'Name of original optical scan')
    return SpectralRecord(('cw-' if witness else 'cc-')+mark[:24],mark,label,kind,header,internal,check)


def _coherent_spectral_axes(source,reference,shape):
    calibration=source.document(reference)
    size=shape[1]
    choices=('actual_wavenumber_k_native_rad_mm','optical_k_rad_mm','recorded_k_rad_mm')
    name=next((option for option in choices if option in calibration),None)
    require(name is not None,'The native spectral sensor lacks independently measured wavenumbers.')
    k=np.asarray([finite(entry,'Actual spectral wavenumber, rad/mm',.0001,200000.)
                  for entry in ordered(calibration.get(name),'Original camera spectral coordinate calibration',size,size)])
    require(np.ptp(k)>.1 and (np.all(np.diff(k)>0.) or np.all(np.diff(k)<0.)),
            'The wavenumber camera original needs a strictly ordered physical calibration.',422)
    gain=np.asarray([finite(entry,'Measured optical flat spectral gain',.00001,15.)
                     for entry in ordered(calibration.get('native_flat_energy_by_pixel',[1.]*size),'Original spectral white reference',size,size)])
    p=calibration.get('actual_dispersion_phase_radians')
    physical_phase=np.asarray([finite(item,'Independent recorded original spectral phase',-1e4,1e4)
                 for item in ordered(p,'Independent spectral phase calibration record',size,size)]) if p is not None else None
    return k,gain,physical_phase


def open_spectra(data):
    source=read_record(data)
    defaults=ALIASES[source.kind]
    header=source.manifest
    real=member_name(header.get('native_real_detector_exposure',defaults[0]))
    nominal_quad=header.get('native_quadrature_detector_exposure',defaults[1])
    if nominal_quad and nominal_quad not in source.members and 'native_quadrature_detector_exposure' not in header:
        nominal_quad=None
    quad=member_name(nominal_quad) if nominal_quad else None
    reference=member_name(header.get('measured_detector_k_calibration_file',defaults[2]))
    measured=native_camera_plane(source.asset(real))
    pair=original_quadrature_plane(source,real,quad,measured)
    support=header.get('original_native_spectral_coverage_file')
    if support is None and 'spectrometer/detector-independent-coverage.png' in source.members:
        support='spectrometer/detector-independent-coverage.png'
    certainty=native_camera_plane(source.asset(support),measured.shape,True) if support else np.ones(measured.shape,bool)
    require(measured.shape[1]>=64,'An optical depth reconstruction needs a useful number of independently acquired spectral bins.')
    k,gain,phase=_coherent_spectral_axes(source,reference,measured.shape)
    dark=finite(header.get('camera_dark_fraction',.0),'Measured native spectral detector dark fraction',0.,.6)
    if source.kind==DISPERSION:
        baseline=.5
    else:
        baseline=header.get('verified_real_quadrature_optical_baseline')
        if baseline is not None:
            baseline=finite(baseline,'Separate measured optical center reference',0.,.95)
    spacing=finite(header.get('calibrated_optical_stage_mm_per_scan_line',.040),'Independently recorded optical sample pitch',.0001,50.)
    return NativeSpectra(source,real,quad,reference,support,measured,pair,certainty,k,gain,phase,dark,baseline,spacing,'actual physical spectral pixel sequence')
