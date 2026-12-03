"""Retain original camera packages, independent witnesses, and reproducible optical readings."""

from contextlib import contextmanager
from datetime import datetime,timezone
from functools import lru_cache
from pathlib import Path
import sqlite3

from . import VERSION
from .archive import open_spectra,read_record
from .catalog import calculated,checked_operation
from .schema import as_id,as_sha,canonical,checksum,mapping,parse_json,require,title_text


MAX_READING_BYTES=18*1024*1024
MAX_STORAGE=1024*1024*1024
MAX_ORIGINALS=135
MAX_READINGS_PER_CASE=120
RECEIPT='coherecross-spectral-reading-v1'

SCHEMA='''
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY, sha TEXT UNIQUE NOT NULL, bytes INTEGER NOT NULL, title TEXT NOT NULL,
    filename TEXT NOT NULL, native_role TEXT NOT NULL CHECK(native_role IN ('camera','witness')),
    recorded TEXT NOT NULL, note TEXT NOT NULL, specimen TEXT, simulated INTEGER NOT NULL,
    payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS connections (
    camera TEXT REFERENCES sources(id) ON DELETE RESTRICT,
    witness TEXT REFERENCES sources(id) ON DELETE RESTRICT,
    written TEXT NOT NULL, PRIMARY KEY (camera,witness)
);
CREATE TABLE IF NOT EXISTS readings (
    id TEXT PRIMARY KEY, sha TEXT UNIQUE NOT NULL, created TEXT NOT NULL, title TEXT NOT NULL,
    primary_id TEXT NOT NULL REFERENCES sources(id) ON DELETE RESTRICT,
    secondary_id TEXT REFERENCES sources(id) ON DELETE RESTRICT,
    operation TEXT NOT NULL, receipt BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS optical_visit_reading ON readings (primary_id,created,id);
CREATE INDEX IF NOT EXISTS optical_visit_witness ON connections (camera,written,witness);
'''
PUBLIC_FIELDS='id,sha,bytes,title,filename,native_role,recorded,note,specimen,simulated'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def key(value,kind):
    symbol=as_id(value,'Recorded original optical source identifier')
    require(symbol.startswith(kind) and len(symbol)==len(kind)+24 and all(n in '0123456789abcdef' for n in symbol[len(kind):]),
            'The original optical identifier is incompatible with the requested camera or instrument role.')
    return symbol


def _original_payload(data,role):
    if role=='camera':
        return open_spectra(data).source
    require(role=='witness','Choose an original optical station role.')
    return read_record(data,witness=True)


def _read_summary(row):
    return {'id':row['id'],'sha256':row['sha'],'bytes':row['bytes'],'title':row['title'],'filename':row['filename'],
            'role':row['native_role'],'recorded':row['recorded'],'note':row['note'],'specimen':row['specimen'],'simulated':bool(row['simulated'])}


def _fingerprint(document):
    properties={'id','sha256','created'}
    return checksum(canonical({name:value for name,value in document.items() if name not in properties}))


def check_reading(value):
    document=mapping(value,'Archival optical measurement receipt')
    require(document.get('schema')==RECEIPT,'This recorded optical finding uses an unsupported receipt format.')
    serial=as_sha(document.get('sha256'))
    identifier=key(document.get('id'),'cf-')
    require(identifier=='cf-'+serial[:24] and serial==_fingerprint(document),'An archived optical reading changed its immutable fingerprint.',409)
    body=mapping(document.get('calculated'),'Archive measured optical original')
    primary=key(body.get('native_camera_ID'),'cc-')
    primary_hash=as_sha(body.get('native_camera_original_sha256'))
    require(primary=='cc-'+primary_hash[:24],'Saved measurement uses an inconsistent native optical source identity.',409)
    operation=checked_operation(body.get('measurement'))
    second=body.get('secondary_native_camera_ID')
    if second is not None:
        secondary=key(second,'cc-')
        second_hash=as_sha(body.get('secondary_native_camera_sha256'))
        require(secondary!=primary and secondary=='cc-'+second_hash[:24],'Saved optical comparison uses an inconsistent independent native camera identity.',409)
    else:
        require(body.get('secondary_native_camera_sha256') is None,'There is no independent camera source for this saved reading.',409)
    require(operation.second==(None if second is None else 'camera'),'Optical reading role and original references disagree.',409)
    mapping(body.get('original_measurement_settings'),'Original optical measurement settings')
    mapping(body.get('optical_observation'),'Saved physical optical result')
    title_text(document.get('display'),'Original optical reading title',135)
    title_text(document.get('created'),'Optical reading archival time',60)
    title_text(document.get('engine'),'Optical reading engine version',35)
    return document


def new_reading(title,body):
    document={'schema':RECEIPT,'display':title,'engine':VERSION,'calculated':body}
    digest=_fingerprint(document)
    return {'id':'cf-'+digest[:24],'sha256':digest,'created':now(),**document}


def _filename(value):
    printable=title_text(value,'Physical original filename',210)
    leaf=printable.replace('\\','/').rsplit('/',1)[-1]
    return leaf or 'spectral-original.zip'


class OpticalLedger:
    def __init__(self,folder):
        target=Path(folder).expanduser()
        target.mkdir(parents=True,exist_ok=True)
        self.location=target/'coherecross.sqlite3'
        with self.database() as connection:
            connection.execute('PRAGMA journal_mode=WAL')
            current=connection.execute('PRAGMA user_version').fetchone()[0]
            require(current in (0,1),'The retained optical original volume has an unsupported schema.',500)
            connection.executescript(SCHEMA)
            connection.execute('PRAGMA user_version=1')

    @contextmanager
    def database(self):
        connection=sqlite3.connect(self.location,timeout=15.,isolation_level=None)
        connection.row_factory=sqlite3.Row
        connection.execute('PRAGMA foreign_keys=ON')
        connection.execute('PRAGMA busy_timeout=15000')
        connection.execute('PRAGMA synchronous=FULL')
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self):
        with self.database() as connection:
            try:
                connection.execute('BEGIN IMMEDIATE')
                yield connection
                connection.execute('COMMIT')
            except BaseException:
                if connection.in_transaction:
                    connection.execute('ROLLBACK')
                raise

    def _source(self,connection,identity,with_payload=False):
        require(isinstance(identity,str) and identity[:3] in ('cc-','cw-'),'Choose a native optical camera or independent reference identity.')
        checked=key(identity,identity[:3])
        fields=PUBLIC_FIELDS+(',payload' if with_payload else '')
        row=connection.execute(f'SELECT {fields} FROM sources WHERE id=?',(checked,)).fetchone()
        require(row is not None,'The physically acquired optical archive is missing.',404)
        return row

    def _check_digest(self,connection,identity,known):
        row=self._source(connection,identity)
        require(row['sha']==known,'Retained original optical SHA-256 differs from the recorded measurement.',409)
        return row

    def health(self):
        with self.database() as connection:
            totals=connection.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM sources').fetchone()
            measured=connection.execute('SELECT COUNT(*) FROM readings').fetchone()[0]
        return {'status':'ok','engine':VERSION,'original_archives':totals[0],'retained_native_bytes':totals[1],'saved_optical_readings':measured}

    def originals(self):
        with self.database() as connection:
            rows=connection.execute(f'SELECT {PUBLIC_FIELDS} FROM sources ORDER BY recorded DESC, id').fetchall()
        return [_read_summary(row) for row in rows]

    def describe(self,identity):
        with self.database() as connection:
            return _read_summary(self._source(connection,identity))

    def raw(self,identity):
        with self.database() as connection:
            row=self._source(connection,identity,True)
        result=bytes(row['payload'])
        require(len(result)==row['bytes'] and checksum(result)==row['sha'],'The retained original optical archive failed its byte-for-byte conservation check.',409)
        return result,_read_summary(row)

    @lru_cache(maxsize=4)
    def camera(self,identity):
        key(identity,'cc-')
        data,_summary=self.raw(identity)
        original=open_spectra(data)
        require(original.source.key==identity,'This retains another camera source under an incompatible identity.',409)
        return original

    @lru_cache(maxsize=3)
    def witness(self,identity):
        key(identity,'cw-')
        data,_summary=self.raw(identity)
        original=read_record(data,witness=True)
        require(original.key==identity,'This retains another optical witness under an incompatible identity.',409)
        return original

    def _insert_source(self,connection,original,data,filename,note,role):
        cached=connection.execute('SELECT sha,native_role FROM sources WHERE id=?',(original.key,)).fetchone()
        if cached is not None:
            require(cached['sha']==original.archive_sha and cached['native_role']==role,'Another acquired optical archive already uses this exact identity.',409)
            return False
        count,size=connection.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM sources').fetchone()
        require(count<MAX_ORIGINALS and size+len(data)<=MAX_STORAGE,'The local workbench optical original volume is full.',413)
        specimen=original.manifest.get('same_inert_specimen',original.manifest.get('instrument_observed_inert_specimen'))
        specimen=title_text(specimen,'Original inert specimen identity',130) if specimen is not None else None
        connection.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                           (original.key,original.archive_sha,len(data),original.title,_filename(filename),role,now(),note,specimen,int(original.demonstration),data))
        return True

    def upload(self,data,filename,note='',role='camera'):
        original=_original_payload(data,role)
        comment=title_text(note,'Original optical acquisition note',370)
        with self.transaction() as connection:
            created=self._insert_source(connection,original,data,filename,comment,role)
        return self.describe(original.key),created

    def _connect(self,connection,camera,witness):
        linked=self._source(connection,key(camera,'cc-'))
        independent=self._source(connection,key(witness,'cw-'))
        if linked['specimen'] and independent['specimen']:
            require(linked['specimen']==independent['specimen'],'Independent optical specimen witness does not describe the same inert original.',409)
        connection.execute('INSERT OR IGNORE INTO connections VALUES (?,?,?)',(camera,witness,now()))

    def connect(self,camera,witness):
        with self.transaction() as connection:
            self._connect(connection,camera,witness)
        return self.associated(camera)

    def associated(self,camera):
        with self.database() as connection:
            self._source(connection,key(camera,'cc-'))
            rows=connection.execute('SELECT witness FROM connections WHERE camera=? ORDER BY written,witness',(camera,)).fetchall()
            return [_read_summary(self._source(connection,row['witness'])) for row in rows]

    def reading_index(self,identity):
        with self.database() as connection:
            self._source(connection,key(identity,'cc-'))
            rows=connection.execute('SELECT id,sha,created,title,primary_id,secondary_id,operation FROM readings WHERE primary_id=? ORDER BY created DESC,id',
                                    (identity,)).fetchall()
        return [dict(row) for row in rows]

    def read(self,identity):
        with self.database() as connection:
            row=connection.execute('SELECT receipt FROM readings WHERE id=?',(key(identity,'cf-'),)).fetchone()
        require(row is not None,'The optically measured saved reading does not exist.',404)
        return check_reading(parse_json(bytes(row['receipt']),'Retained optical measurement',MAX_READING_BYTES))

    def calculate(self,camera,operation,controls,secondary=None):
        return calculated(self.camera(camera),operation,controls,self.camera(secondary) if secondary is not None else None)

    def _insert_reading(self,connection,reading):
        value=check_reading(reading)
        raw=canonical(value)
        require(len(raw)<=MAX_READING_BYTES,'Narrow the measured optical raster before retaining this reading.',413)
        body=value['calculated']
        primary=body['native_camera_ID']
        self._check_digest(connection,primary,body['native_camera_original_sha256'])
        secondary=body.get('secondary_native_camera_ID')
        if secondary is not None:
            self._check_digest(connection,secondary,body['secondary_native_camera_sha256'])
        existing=connection.execute('SELECT id FROM readings WHERE sha=?',(value['sha256'],)).fetchone()
        if existing is not None:
            return existing['id'],False
        count=connection.execute('SELECT COUNT(*) FROM readings WHERE primary_id=?',(primary,)).fetchone()[0]
        require(count<MAX_READINGS_PER_CASE,'The original optical camera case has reached its saved reading limit.',413)
        connection.execute('INSERT INTO readings VALUES(?,?,?,?,?,?,?,?)',
                           (value['id'],value['sha256'],value['created'],value['display'],primary,secondary,body['measurement'],raw))
        return value['id'],True

    def save(self,camera,operation,controls,secondary,title):
        selected=title_text(title,'Archived optical measurement title',135)
        require(bool(selected),'Provide a title for this actual optical measurement.')
        result=self.calculate(camera,operation,controls,secondary)
        with self.transaction() as connection:
            identity,created=self._insert_reading(connection,new_reading(selected,result))
        return self.read(identity),created

    def restore(self,packages,links,readings):
        added=0
        saved=0
        with self.transaction() as connection:
            for record,blob,name,note,role in packages:
                added+=self._insert_source(connection,record,blob,name,note,role)
            for camera,witness in links:
                self._connect(connection,camera,witness)
            for reading in readings:
                _inserted,created=self._insert_reading(connection,reading)
                saved+=created
        return {'new_native_original_packages':added,'restored_optical_readings':saved}

    def audit_evidence(self,identity):
        native,metadata=self.raw(identity)
        source=_original_payload(native,metadata['role'])
        require(source.key==identity,'The retained native optical archive has an unexpected role or identity.',409)
        files=[]
        for path,signature in source.signatures.items():
            member=source.asset(path)
            files.append({'original_member':path,'original_byte_size':len(member),'exact_original_member_sha256':signature})
        readings=[]
        attachments=[]
        if metadata['role']=='camera':
            for related in self.associated(identity):
                blob,info=self.raw(related['id'])
                independent=_original_payload(blob,info['role'])
                require(independent.key==related['id'],'An associated independent optical witness changed its exact original identity.',409)
                attachments.append({'native_witness_id':independent.key,'native_witness_original_sha256':independent.archive_sha,
                                    'native_witness_verified_members':len(independent.signatures)})
            for summary in self.reading_index(identity):
                saved=self.read(summary['id'])
                body=saved['calculated']
                require(body['native_camera_ID']==identity and body['native_camera_original_sha256']==source.archive_sha,
                        'A retained optical observation references another primary optical camera.',409)
                other=body['secondary_native_camera_ID']
                cross=None
                if other is not None:
                    _raw,retained=self.raw(other)
                    require(retained['sha256']==body['secondary_native_camera_sha256'],
                            'The independently acquired comparison original no longer matches its recorded measurement.',409)
                    cross={'identification':other,'optical_comparison_original_sha256':retained['sha256']}
                readings.append({'reading_id':saved['id'],'exact_native_optical_reading_sha256':saved['sha256'],
                                 'recorded_comparison_evidence':cross})
        return {'original_measurement_role':metadata['role'],'verified_original_archive_sha256':source.archive_sha,
                'verified_native_optical_original_members':files,'verified_retained_native_optical_readings':readings,
                'associated_native_witness_originals_reopened':attachments}
