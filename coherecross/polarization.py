"""Resolve measured depth polarization using actually independent camera channel recordings."""

from dataclasses import replace
import math

import numpy as np

from .archive import native_camera_plane,original_quadrature_plane
from .axial import _parabolic_position
from .reconstruction import native_depth_section
from .schema import as_id,finite,mapping,member_name,ordered,require,setting


def detector_polarization_axes(case,controls):
    asset=controls.get('independent_polarization_optical_channel_card','calibration/independent-polarization-channel-reference.json')
    data=case.source.document(asset)
    channels=mapping(data.get('optically_distinct_native_detector_channels'),'Section analyzer direction camera channels')
    archives=[]
    used=set()
    for role in ('horizontal','vertical'):
        channel=mapping(channels.get(role),'One polarized optical detector')
        names=[member_name(channel.get(key)) for key in ('original_real_camera','original_quadrature_camera')]
        require(names[0]!=names[1] and not set(names)&used,'Independent analyzer states need distinct originally acquired raw camera signals.')
        used.update(names)
        real=native_camera_plane(case.source.asset(names[0]),case.shape)
        quadrature=original_quadrature_plane(case.source,names[0],names[1],real)
        gain=finite(channel.get('independent_calibrated_linear_gain'),'Measured field transfer gain for analyzer channel',.003,15.)
        extinction=finite(channel.get('measured_independent_analyzer_extinction_power_fraction'),'Measured wrong-axis analyzer transmission',0.,.25)
        angle=finite(channel.get('physically_verified_original_analyzer_degrees'),'Measured optical analyzer angle in degrees',-180.,180.)
        digest=[case.source.signatures[item] for item in names]
        camera=replace(case,original_real=real,original_quadrature=quadrature,real_member=names[0],quadrature_member=names[1])
        archives.append({'role':role,'record':camera,'field_gain':gain,'original_optical_power_leak':extinction,'analyzer_angle':angle,
                         'source_member_sha256':digest,'source_members':names})
    delta=abs(np.mod(archives[1]['analyzer_angle']-archives[0]['analyzer_angle']+90.,180.)-90.)
    maximum=setting(controls,'independent_polarization_maximum_axis_error_degrees',2.,.001,20.)
    require(abs(90.-delta)<=maximum,'The measured detector analyzer directions cannot establish independently observed orthogonal depth polarization.')
    metric=finite(data.get('original_analyzer_relative_phase_rad',0.),'Measured complex phase between optical analyzer channels',-18.,18.)
    return archives,metric,asset


def _polarized_windows(case,controls):
    requested=controls.get('original_polarization_probe_depth_windows')
    if requested is None:
        asset='calibration/independent-depth-polarization-sites.json'
        cards=case.source.document(asset)
        values=cards.get('native_polarization_probe_sites')
    else:
        values=requested
    sites=[]
    for item in ordered(values,'Native material depth polarization read sites',1,180):
        row=mapping(item,'Original polarization site')
        name=as_id(row.get('inert_site_id'),'Polarization site name')
        position=case.station(row.get('original_Aline_station'))
        one,two=ordered(row.get('independent_selected_depth_window_mm'),'Witnessed optical depth window',2,2)
        lower=finite(one,'First supported polarized optical depth',-10.,10.)
        upper=finite(two,'Last supported polarized optical depth',lower+.0002,10.)
        known=row.get('independent_true_stokes_azimuth_degrees')
        known=finite(known,'Actual independent polarization direction reference',-180.,180.) if known is not None else None
        sites.append({'label':name,'station':position,'minimum':lower,'maximum':upper,'physical_held_reference_degrees':known})
    return sites


def _separate_field_components(first,second,first_gain,second_gain,phase):
    left=first/first_gain
    right=second/second_gain*np.exp(-1j*phase)
    return left,right


def _measured_stokes(first,second,floor):
    a=abs(first)
    b=abs(second)
    total=a*a+b*b
    if a*a+b*b<floor**2:
        return None
    cross=first*np.conj(second)
    q=(a*a-b*b)/total
    u=2*cross.real/total
    v=-2*cross.imag/total
    return {'observed_native_Stokes_Q_fraction':float(q),'observed_native_Stokes_U_fraction':float(u),
            'observed_native_Stokes_V_fraction':float(v),'measured_depth_polarization_ellipse_azimuth_degrees':float(.5*np.rad2deg(np.arctan2(u,q))),
            'measured_depth_polarization_ellipticity_degrees':float(.5*np.rad2deg(np.arcsin(np.clip(v,-1.,1.)))),
            'measured_original_polarized_depth_power':float(total)}


def _polarization_site(deep,other,site,channels,phase,floor):
    one=deep.sample_station_origin
    cur=site['station']-one
    nominal=site['physical_held_reference_degrees']
    row={'physical_depth_polarization_site':site['label'],'native_camera_polarized_Aline':site['station'],
         'independent_true_original_analyzer_azimuth_deg':nominal,'physically_resolved_optical_depth_mm':None}
    if not 0<=cur<len(deep.support) or not deep.support[cur] or not other.support[cur]:
        return {**row,'depth_polarization_status':'original spectral supports do not both contain this station'}
    moment=(deep.axes>=site['minimum'])&(deep.axes<=site['maximum'])
    if int(moment.sum())<4:
        return {**row,'depth_polarization_status':'original optical section did not sample enough depth points'}
    one,two=_separate_field_components(deep.data[cur],other.data[cur],channels[0]['field_gain'],channels[1]['field_gain'],phase)
    strength=np.hypot(np.abs(one),np.abs(two))
    where=np.flatnonzero(moment)
    best=int(where[np.argmax(strength[where])])
    wave=_measured_stokes(one[best],two[best],floor)
    if wave is None:
        return {**row,'depth_polarization_status':'actual optical power insufficient in both detector exposures'}
    angle=wave['measured_depth_polarization_ellipse_azimuth_degrees']
    error=abs((angle-nominal+90.)%180.-90.) if nominal is not None else None
    return {**row,**wave,'physically_resolved_optical_depth_mm':_parabolic_position(deep.axes,strength,best),
            'depth_polarization_status':'observed','independent_held_axial_azimuth_error_deg':error}


def depth_resolved_native_polarization(case,controls):
    channels,phase,asset=detector_polarization_axes(case,controls)
    observations=_polarized_windows(case,controls)
    physical=native_depth_section(channels[0]['record'],{**controls,'read_independent_original_quadrature':True})
    orthogonal=native_depth_section(channels[1]['record'],{**controls,'read_independent_original_quadrature':True})
    floor=setting(controls,'physical_polarized_depth_power_floor',.009,.0001,.5)
    limit=setting(controls,'maximum_held_depth_polarization_angle_error_degrees',4.,.001,60.)
    records=[]
    for site in observations:
        measured=_polarization_site(physical,orthogonal,site,channels,phase,floor)
        supported=measured.get('independent_held_axial_azimuth_error_deg')
        records.append({**measured,'independent_depth_polarization_reference_qualified':supported<=limit if supported is not None else None})
    archive=[{value:key for value,key in channel.items() if value!='record'} for channel in channels]
    return {'exact_independent_analyzer_card_sha256':case.source.signatures[asset],'physically_separate_polarized_camera_originals':archive,
            'native_depth_resolved_coherent_polarization_sites':records,'original_optical_analyzer_handedness':'wavenumber ordered by actual calibration'}


def material_polarized_retardance_between_native_interfaces(case,controls):
    measured=depth_resolved_native_polarization(case,controls)
    site_map={item['physical_depth_polarization_site']:item for item in measured['native_depth_resolved_coherent_polarization_sites']}
    source=ordered(controls.get('explicit_original_site_pairs_for_retardance'),'Two independently selected optical layer polarization sites per comparison',1,70)
    evidence=[]
    for item in source:
        first,second=ordered(item,'One same-station optical layer pair',2,2)
        a=site_map.get(as_id(first,'First original optical layer polarization member'))
        b=site_map.get(as_id(second,'Second original optical layer polarization member'))
        require(a is not None and b is not None and a['native_camera_polarized_Aline']==b['native_camera_polarized_Aline'],
                'Choose two separately supported sites on the same native polarization A-line.')
        if a['physically_resolved_optical_depth_mm'] is None or b['physically_resolved_optical_depth_mm'] is None:
            result=None
        else:
            vector1=[a[key] for key in ('observed_native_Stokes_Q_fraction','observed_native_Stokes_U_fraction','observed_native_Stokes_V_fraction')]
            vector2=[b[key] for key in ('observed_native_Stokes_Q_fraction','observed_native_Stokes_U_fraction','observed_native_Stokes_V_fraction')]
            result=math.degrees(math.acos(np.clip(np.dot(vector1,vector2),-1.,1.)))
        evidence.append({'first_native_depth_polarization_site':first,'second_native_depth_polarization_site':second,
                         'original_optical_reflection_state_angular_difference_deg':result,
                         'native_measured_Aline_station':a['native_camera_polarized_Aline']})
    return {'exact_orthogonal_original_analyzer_card_sha256':measured['exact_independent_analyzer_card_sha256'],
            'measured_original_polarized_state_differences_between_supported_material_reflectors':evidence}
