"""Spectral coherence archive limits and optical measurement value validation."""

import json
from hashlib import sha256
import math
from pathlib import PurePosixPath
import re

MAX_COMPRESSED=52*1024*1024
MAX_OPTICAL_EXPANSION=155*1024*1024
MAX_FRAME_BYTES=17*1024*1024
MAX_SENSOR_SIDE=4096
MAX_SOLVER_PIXELS=2500000
MAX_JSON_BYTES=4*1024*1024
ID=re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}\Z')
SHA256=re.compile(r'[a-f0-9]{64}\Z')


class CoherenceError(ValueError):
    def __init__(self,issue,status=400):
        super().__init__(issue)
        self.status=status


def require(predicate,reason,status=400):
    if not predicate:
        raise CoherenceError(reason,status)


def checksum(blob):
    return sha256(blob).hexdigest()


def finite(value,name,minimum,maximum):
    require(type(value) in (int,float) and minimum<=value<=maximum and math.isfinite(value),f'{name} must be a finite number from {minimum} to {maximum}.')
    return float(value)


def whole(value,name,minimum,maximum):
    require(type(value) is int and minimum<=value<=maximum,f'{name} must be a whole number from {minimum} to {maximum}.')
    return value


def setting(controls,name,default,minimum,maximum):
    return finite(controls.get(name,default),name.replace('_',' ').capitalize(),minimum,maximum)


def option(controls,name,default,choices):
    value=controls.get(name,default)
    require(isinstance(value,str) and value in choices,f'{name.replace("_"," ").capitalize()} requires a recorded optical option.')
    return value


def as_id(value,name):
    require(isinstance(value,str) and ID.fullmatch(value),f'{name} needs a simple archive identifier.')
    return value


def title_text(value,name,maximum=160):
    require(isinstance(value,str) and '\0' not in value and len(value)<=maximum,f'{name} cannot exceed {maximum} characters.')
    return value.strip()


def as_sha(value):
    require(isinstance(value,str) and SHA256.fullmatch(value),'An original recorded member requires an exact SHA-256.')
    return value


def member_name(value):
    require(isinstance(value,str) and 0<len(value)<=210 and '\\' not in value,'Use a canonical relative name for each optical original.')
    path=PurePosixPath(value)
    require(not path.is_absolute() and value==path.as_posix(),'Optical file paths must stay relative to the original ZIP.')
    for part in path.parts:
        as_id(part,'Optical path component')
    return value


def ordered(value,name,minimum=0,maximum=2048):
    require(isinstance(value,list) and minimum<=len(value)<=maximum,f'{name} needs from {minimum} to {maximum} members.')
    return value


def mapping(value,name):
    require(isinstance(value,dict),f'{name} requires a keyed optical document.')
    return value


def _native_pairs(values):
    result={}
    for key,value in values:
        require(key not in result,'A physical receipt cannot repeat a JSON member.')
        result[key]=value
    return result


def _nonfinite(value):
    raise CoherenceError('An original optical control cannot use a non-finite number.')


def parse_json(blob,name,limit=MAX_JSON_BYTES):
    require(len(blob)<=limit,f'{name} exceeds the allowed original text size.',413)
    try:
        return json.loads(blob.decode('utf-8'),object_pairs_hook=_native_pairs,parse_constant=_nonfinite)
    except (UnicodeError,json.JSONDecodeError,RecursionError) as failure:
        raise CoherenceError(f'{name} cannot be read as an optical document.') from failure


def canonical(value):
    try:
        return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    except (ValueError,TypeError,OverflowError) as failure:
        raise CoherenceError('The saved optical observation contains an unsupported value.') from failure


def xy_crop(value,width,height):
    left,top,right,bottom=ordered(value,'Original sensor rectangle',4,4)
    x0=whole(left,'First original column',0,width-1)
    y0=whole(top,'First original row',0,height-1)
    return x0,y0,whole(right,'Exclusive sensor column',x0+1,width),whole(bottom,'Exclusive sensor row',y0+1,height)
