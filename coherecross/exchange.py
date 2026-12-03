"""Transfer exact source packages and reproducible spectral measurements between benches."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import ZIP_DEFLATED,ZipFile

from .archive import checked_zip,stored_bytes,zip_entries
from .ledger import MAX_READING_BYTES,_original_payload,check_reading,key
from .schema import MAX_COMPRESSED,as_sha,canonical,checksum,mapping,member_name,ordered,parse_json,require,title_text


PACKAGE='coherecross-original-exchange-v1'
INDEX='spectral-case-index.json'
MAX_PORTABLE=110*1024*1024
MAX_EXPANDED=135*1024*1024
MAX_FINDINGS=24
MAX_LINKS=12


@dataclass(frozen=True)
class Exchange:
    case: str
    originals: tuple
    links: tuple
    readings: tuple
    sha: str

    def verification(self):
        return {'exact_exchange_sha256':self.sha,'archived_original_primary_camera':self.case,
                'exact_reopened_original_package_count':len(self.originals),'exact_reopened_optical_reading_count':len(self.readings),
                'same_archive_members_sha256_verified':True,'retained_witness_association_count':len(self.links)}


def _original_card(ledger,identity):
    original,summary=ledger.raw(identity)
    name=f'originals/{identity}.zip'
    return ({'native_input_id':identity,'exact_archive_member':name,'source_sha256':summary['sha256'],'original_type':summary['role'],
             'original_filename':summary['filename'],'recorded_case_note':summary['note']},(name,original))


def package(ledger,identity,selection):
    camera=key(identity,'cc-')
    ledger.describe(camera)
    index=ledger.reading_index(camera)
    known={row['id'] for row in index}
    if selection is None:
        chosen=[row['id'] for row in index]
    else:
        chosen=[key(row,'cf-') for row in ordered(selection,'Selected optical saved findings',0,MAX_FINDINGS)]
    require(len(chosen)<=MAX_FINDINGS and len(chosen)==len(set(chosen)),'Choose a limited set of unique saved optical readings to export.')
    require(set(chosen)<=known,'Saved optical readings travel with their originating camera archive.',409)
    findings=[ledger.read(one) for one in chosen]
    second={one['calculated']['secondary_native_camera_ID'] for one in findings if one['calculated']['secondary_native_camera_ID'] is not None}
    tied=ledger.associated(camera)
    linked=[item['id'] for item in tied]
    require(len(linked)<=MAX_LINKS,'Choose a camera with fewer associated independent optical witnesses to make this package.',413)
    originals=[camera,*sorted(second),*linked]
    inventory=[]
    entries=[]
    for identity in originals:
        source,member=_original_card(ledger,identity)
        inventory.append(source)
        entries.append(member)
    findings_index=[]
    for finding in findings:
        identity=finding['id']
        name=f'readings/{identity}.json'
        raw=canonical(finding)
        findings_index.append({'native_optical_reading_id':identity,'exact_reading_member':name,'physical_reading_member_sha256':checksum(raw)})
        entries.append((name,raw))
    document=canonical({'schema':PACKAGE,'camera_source_id':camera,'native_optical_source_packages':inventory,
                        'associated_independent_optical_witnesses':linked,'saved_spectral_findings':findings_index})
    require(len(document)+sum(len(raw) for _,raw in entries)<=MAX_EXPANDED,'The portable spectral exchange exceeds its permitted expanded size.',413)
    output=BytesIO()
    with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=4) as archive:
        archive.writestr(INDEX,document)
        for name,raw in entries:
            archive.writestr(name,raw)
    result=output.getvalue()
    require(len(result)<=MAX_PORTABLE,'The portable spectral exchange exceeds compressed storage capacity.',413)
    return result


def _unpack_original(reader,known,value):
    card=mapping(value,'Exact native archive membership card')
    role=card.get('original_type')
    require(role in ('camera','witness'),'This package includes an incompatible original optical source role.')
    identity=key(card.get('native_input_id'),'cc-' if role=='camera' else 'cw-')
    name=member_name(card.get('exact_archive_member'))
    require(name==f'originals/{identity}.zip','Portable spectral source file identity does not agree with the original manifest.')
    raw=stored_bytes(reader,known,name)
    digest=as_sha(card.get('source_sha256'))
    require(checksum(raw)==digest,'The portable optical source was edited after export.',409)
    filename=title_text(card.get('original_filename'),'Portable optical original filename',210)
    note=title_text(card.get('recorded_case_note'),'Portable optical archival note',370)
    original=_original_payload(raw,role)
    require(original.key==identity,'An acquired original source carries a different camera identity.',409)
    return name,(original,raw,filename,note,role)


def inspect_package(raw):
    with checked_zip(raw,MAX_PORTABLE) as archive:
        known=zip_entries(archive,MAX_EXPANDED,MAX_FINDINGS+MAX_LINKS+MAX_FINDINGS+2,MAX_COMPRESSED)
        cards=mapping(parse_json(stored_bytes(archive,known,INDEX),'Optical exchange original index'),'Independently archived spectral camera exchange')
        require(cards.get('schema')==PACKAGE,'The optical workbench requires its native portable case format.')
        primary=key(cards.get('camera_source_id'),'cc-')
        used={INDEX}
        originals={}
        for entry in ordered(cards.get('native_optical_source_packages'),'Original measured optical archives',1,MAX_FINDINGS+MAX_LINKS+1):
            path,source=_unpack_original(archive,known,entry)
            identity=source[0].key
            require(path not in used and identity not in originals,'The portable package repeats a native original source.')
            originals[identity]=source
            used.add(path)
        require(primary in originals,'The main optical camera original is missing from this package.')
        associated=[]
        for chosen in ordered(cards.get('associated_independent_optical_witnesses'),'Associated independent original references',0,MAX_LINKS):
            companion=key(chosen,'cw-')
            require(companion in originals and companion not in associated,'An independent portable optical witness is missing or repeated.')
            associated.append(companion)
        findings=[]
        currently_used={primary,*associated}
        for entry in ordered(cards.get('saved_spectral_findings'),'Associated optical measurement receipts',0,MAX_FINDINGS):
            item=mapping(entry,'Associated optical measurement member')
            identity=key(item.get('native_optical_reading_id'),'cf-')
            name=member_name(item.get('exact_reading_member'))
            require(name==f'readings/{identity}.json' and name not in used,'Portable optical result identity is unique and matches its path.')
            receipt=stored_bytes(archive,known,name)
            require(checksum(receipt)==as_sha(item.get('physical_reading_member_sha256')),'A portable optical reading changed after export.',409)
            mark=check_reading(parse_json(receipt,'Original portable optical reading',MAX_READING_BYTES))
            measured=mark['calculated']
            require(mark['id']==identity and measured['native_camera_ID']==primary and measured['native_camera_original_sha256']==originals[primary][0].archive_sha,
                    'An archived optical reading refers to another camera acquisition.',409)
            second=measured.get('secondary_native_camera_ID')
            if second is not None:
                require(second in originals and measured.get('secondary_native_camera_sha256')==originals[second][0].archive_sha,
                        'A portable optical comparison is missing the separately captured comparison source.',409)
                currently_used.add(second)
            findings.append(mark)
            used.add(name)
        require(used==set(known) and currently_used==set(originals),'The portable optical package contains material outside its declared source inventory.')
        return Exchange(primary,tuple(originals.values()),tuple((primary,witness) for witness in associated),tuple(findings),checksum(raw))


def restore(ledger,raw):
    inspected=inspect_package(raw)
    return {**inspected.verification(),**ledger.restore(inspected.originals,inspected.links,inspected.readings)}
