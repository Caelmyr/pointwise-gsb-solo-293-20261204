"""Render measured sections and physical traces as portable quantitative optics figures."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .schema import option,require,setting,whole


BACKGROUND=(242,246,238)
INK=(24,48,39)
GRID=(186,201,188)
MISSING=((220,226,217),(196,206,197))


@dataclass(frozen=True)
class Presentation:
    data: np.ndarray
    valid: np.ndarray
    title: str
    x_title: str
    y_title: str
    x: np.ndarray
    y: np.ndarray
    area_label: str
    uniform: bool


def _image_inputs(raw,availability):
    data=np.asarray(raw,dtype=float)
    require(data.ndim==2 and min(data.shape)>=1 and data.size<=4_000_000,'This actual optical image geometry is outside the portable render limit.',413)
    if availability is None:
        mask=np.isfinite(data)
    else:
        mask=np.asarray(availability,dtype=bool)
        require(mask.shape==data.shape,'Optical image and original measured support must share the same geometry.')
        mask=mask&np.isfinite(data)
    require(mask.any(),'This original lacks observed optical evidence in the selected image range.')
    return data,mask


def _native_image(query,case):
    operation=query['measurement']
    optics=query['optical_observation']
    caption=query['measurement_label']+'  /  '+case.source.title
    if operation=='section':
        data,valid=_image_inputs(optics['measured_native_section_camera_delay_amplitude'],optics['measured_only_pixels'])
        y=np.asarray(optics['sampled_one_way_optical_delay_axis_mm'])
        station=optics['first_original_Aline_index']
        x=np.arange(station,station+data.shape[1])
        return Presentation(data,valid,caption,'Original A-line station','One-way optical delay / mm',x,y,'Observed coherent magnitude',True)
    if operation=='detector-support':
        data,valid=_image_inputs(optics['coherent_camera_native_intensity_field'],optics['measured_only_pixels'])
        x=np.arange(data.shape[1])
        y=np.arange(data.shape[0])
        return Presentation(data,valid,caption,'Original A-line station','Native spectrometer column',x,y,'Native sensor fraction',True)
    if operation=='receiver':
        data,valid=_image_inputs(optics['original_measured_pupil_intensity'],optics['measured_only_pixels'])
        x=np.arange(data.shape[1])
        y=np.asarray([row['actual_independent_aperture_angle_degrees'] for row in optics['physical_angle_to_original_receiver_observations']])
        return Presentation(data,valid,caption,'Original A-line station','Measured receiver angle / degree',x,y,'Native pupil brightness',True)
    if operation=='volume-en-face':
        data,valid=_image_inputs(optics['native_volume_projected_strength'],optics['measured_only_pixels'])
        y=np.asarray(optics['actual_original_projection_axis_y_in_spectral_stage_mm'])
        x=optics['actual_original_projection_axis_x_start_mm']+np.arange(data.shape[1])*optics['original_spectral_optical_projection_x_spacing_mm']
        return Presentation(data,valid,caption,'Measured X / mm','Measured Y / mm',x,y,'Slab projected magnitude',False)
    return None


def _portable_curve(query):
    observing=query['optical_observation']
    menus={
        'aline':('sampled_native_delay_profile','optical_path_delay_mm','native_amplitude','One-way optical delay / mm','Measured field'),
        'spacing':('actual_native_layer_spacing_profile','original_camera_Aline','optical_oneway_interface_separation_mm','Original A-line station','One-way optical layer separation / mm'),
        'ridge-slope':('native_interface_slope_observations','original_camera_Aline','measured_optical_Aline_slope','Original A-line station','Optical delay slope / mm per mm')
    }
    method=query['measurement']
    if method=='sensitivity':
        return np.asarray(observing['measured_optical_sensitivity_curve']),'Measured one-way optical delay / mm','Original normalized sensitivity'
    if method not in menus:
        return None,None,None
    path,x,y,a,b=menus[method]
    result=[(row[x] if row[x] is not None else np.nan,row[y] if row[y] is not None else np.nan) for row in observing[path]]
    return np.asarray(result),a,b


def _text_renderer(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)


def _unit(value):
    if abs(value)>=100.:
        return format(value,'.1f').rstrip('0').rstrip('.')
    if abs(value)<1.e-4 and value!=0:
        return f'{value:.2e}'
    return f'{value:.5f}'.rstrip('0').rstrip('.')


def _frame(draw,size,title,footer,box):
    major=_text_renderer(23)
    small=_text_renderer(12)
    width,height=size
    draw.rectangle((0,0,width,66),fill=(222,234,223))
    short=title
    while len(short)>6 and draw.textlength(short,font=major)>width-34:
        short=short[:-2].rstrip()
    if short!=title:
        short+='…'
    draw.text((24,21),short,font=major,fill=INK)
    draw.text((24,height-24),footer,font=small,fill=INK)
    draw.rectangle(box,outline=INK,width=1)
    return small


def _color_camera(data,measured,controls,low,high):
    curves=option(controls,'portable_optical_color_scale','log','linear log'.split())
    intensity=np.clip((data-low)/max(high-low,1.e-15),0.,1.)
    if curves=='log':
        intensity=np.log1p(19*intensity)/np.log(20)
    colors=np.empty(data.shape+(3,),dtype=np.uint8)
    colors[:,:,0]=np.where(measured,23+214*intensity,0)
    colors[:,:,1]=np.where(measured,51+159*intensity,0)
    colors[:,:,2]=np.where(measured,44+91*intensity,0)
    parity=np.indices(data.shape).sum(axis=0)%2==0
    colors[~measured&parity]=MISSING[0]
    colors[~measured&~parity]=MISSING[1]
    return Image.fromarray(colors)


def _screen_line_positions(values,start,width,uniform):
    if len(values)==1:
        return np.array([start+width*.5])
    if uniform:
        return start+np.linspace(0.,width,len(values))
    return start+(values-values[0])/max(values[-1]-values[0],1.e-15)*width


def _insert_data_raster(layer,prepared,start,extent,display):
    available_x=_screen_line_positions(display.x,0,extent[0],display.uniform)
    available_y=_screen_line_positions(display.y,0,extent[1],display.uniform)
    if display.uniform:
        layer.paste(prepared.resize(extent,Image.Resampling.NEAREST),start)
        return available_x,available_y
    sample=whole(len(available_y),'Originally acquired parallel optical field row count',1,88)
    previous=extent[1]//max(sample,1)
    if sample>1:
        previous=min(previous,max(3,int(np.min(np.diff(available_y)))*2))
    for row,position in enumerate(available_y):
        thickness=max(2,int(previous*.62))
        location=min(extent[1]-thickness,max(0,int(position-thickness/2)))
        strip=prepared.crop((0,row,prepared.width,row+1)).resize((extent[0],thickness),Image.Resampling.NEAREST)
        layer.paste(strip,(start[0],start[1]+location))
    return available_x,available_y


def _grid_label(draw,font,box,x,y,x_title,y_title,irregular=False):
    left,top,right,bottom=box
    width=right-left
    height=bottom-top
    draw.text((left,top-23),y_title,font=font,fill=INK)
    rules=np.linspace(0,len(x)-1,min(len(x),6),dtype=int)
    for index in rules:
        u=left+width*index/max(1,len(x)-1)
        draw.line((u,bottom,u,bottom+5),fill=INK)
        draw.text((u,bottom+8),_unit(x[index]),anchor='mt',font=font,fill=INK)
    if irregular:
        cues=np.linspace(0,len(y)-1,min(7,len(y)),dtype=int)
        step=(y-y[0])/max(y[-1]-y[0],1.e-12)
    else:
        cues=np.linspace(0,len(y)-1,min(6,len(y)),dtype=int)
        step=np.linspace(0.,1.,len(y))
    for index in cues:
        v=top+height*step[index]
        draw.line((left-5,v,left,v),fill=INK)
        draw.text((left-9,v),_unit(y[index]),anchor='rm',font=font,fill=INK)
    draw.text((left+width*.5,bottom+30),x_title,anchor='mt',font=font,fill=INK)


def _heatmap(canvas,draw,body,controls,box,footer):
    left,top,right,bottom=box
    observation=body.data[body.valid]
    low=setting(controls,'portable_optical_color_lower_quantile',.03,0.,.80)
    high=setting(controls,'portable_optical_color_upper_quantile',.997,low+.0001,1.)
    bounds=np.quantile(observation,[low,high])
    prepared=_color_camera(body.data,body.valid,controls,*bounds)
    _insert_data_raster(canvas,prepared,(left,top),(right-left,bottom-top),body)
    small=_frame(draw,canvas.size,body.title,footer,box)
    _grid_label(draw,small,box,body.x,body.y,body.x_title,body.y_title,not body.uniform)
    draw.text((right,top-23),f'{body.area_label}  {_unit(bounds[0])}–{_unit(bounds[1])}',anchor='rt',fill=INK,font=small)


def _plot_curve(canvas,draw,curve,x_title,y_title,box,title,footer):
    left,top,right,bottom=box
    small=_frame(draw,canvas.size,title,footer,box)
    usable=np.isfinite(curve).all(axis=1)
    require(usable.sum()>=2,'This actual original does not contain enough measured samples for a portable optical profile.')
    minimum=curve[usable].min(axis=0)
    maximum=np.maximum(curve[usable].max(axis=0),minimum+1.e-9)
    x_values=np.linspace(minimum[0],maximum[0],6)
    y_values=np.linspace(maximum[1],minimum[1],6)
    _grid_label(draw,small,box,x_values,y_values,x_title,y_title)
    for y in np.linspace(top,bottom,6)[1:-1]:
        draw.line((left,y,right,y),fill=GRID)
    scale=(curve-minimum)/(maximum-minimum)
    coords=np.column_stack([left+scale[:,0]*(right-left),bottom-scale[:,1]*(bottom-top)])
    edges=np.flatnonzero(np.diff(np.r_[False,usable,False]))
    for start,stop in edges.reshape(-1,2):
        points=[tuple(point) for point in coords[start:stop]]
        if len(points)>=2:
            draw.line(points,width=3,fill=(33,102,77))
        elif len(points)==1:
            x,y=points[0]
            draw.ellipse((x-2,y-2,x+2,y+2),fill=(33,102,77))


def optical_png(case,measurement,controls):
    width=whole(controls.get('portable_optical_plot_width_px',960),'Spectral export figure width',560,1800)
    height=whole(controls.get('portable_optical_plot_height_px',600),'Spectral export figure height',340,1250)
    plot=Image.new('RGB',(width,height),BACKGROUND)
    draw=ImageDraw.Draw(plot)
    area=(96,107,width-50,height-92)
    summary='Native original SHA-256  '+case.source.archive_sha[:24]+'   /   '+measurement['measurement']
    raster=_native_image(measurement,case)
    if raster is not None:
        _heatmap(plot,draw,raster,controls,area,summary)
    else:
        curve,x_title,y_title=_portable_curve(measurement)
        require(curve is not None,'This optical measurement supports its tabular receipt instead of a portable optical image.')
        _plot_curve(plot,draw,curve,x_title,y_title,area,measurement['measurement_label']+'  /  '+case.source.title,summary)
    buffer=BytesIO()
    plot.save(buffer,format='PNG',optimize=False)
    return buffer.getvalue()
