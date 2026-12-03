"""Local spectrometer workbench and exact optical original routes."""

import os
from io import BytesIO
from pathlib import Path
from flask import Flask,abort,send_file,request
from werkzeug.exceptions import HTTPException

from .archive import member_name
from .catalog import operation_menu
from .exchange import MAX_PORTABLE,package,inspect_package,restore
from .intake import inspected_original_before_storage
from .ledger import OpticalLedger
from .original_witness import WITNESS_OPERATIONS,measure_original_witness
from .rendering import optical_png
from .reporting import optical_measurement_csv,verify_saved_optical_replay
from .schema import CoherenceError,MAX_COMPRESSED,mapping,require


PACKAGE=Path(__file__).resolve().parent
STATIC=PACKAGE.parent/'static'
DEMO_DIR=PACKAGE/'fixtures'
DEMO_INDEX={
    'layered':('native-transparent-laminate.zip','Two-plane laminate'),
    'tilted':('native-laminate-angle.zip','Laminate at +20°'),
    'volume':('native-parallel-volume.zip','Measured parallel sections'),
    'dispersion':('native-dispersion-calibration.zip','Dispersion calibration'),
    'axial':('native-axial-repeat.zip','Axial repeat standard'),
    'instrument':('native-optical-bench-standards.zip','Detector and phase standards'),
    'lateral':('native-lateral-transfer-standard.zip','Lateral optical target'),
    'lateral-second':('native-lateral-other-objective.zip','Second optical objective')
}


def _json():
    return mapping(request.get_json(),'Optical workbench request')


def _upload(limit):
    native=request.files.get('archive')
    require(native is not None,'Choose a retained original camera ZIP to import.')
    contents=native.stream.read(limit+1)
    require(bool(contents),'The imported optical archive is empty.')
    require(len(contents)<=limit,'The acquired optical package exceeds its upload limit.',413)
    return contents,native.filename or 'spectral-original.zip'


def create_app(storage=None):
    app=Flask(__name__,static_folder=str(STATIC),static_url_path='/static')
    app.config.update(MAX_CONTENT_LENGTH=MAX_PORTABLE+1024*1024,JSON_SORT_KEYS=False)
    ledger=OpticalLedger(storage or os.environ.get('COHERECROSS_DATA','local-optics'))
    app.extensions['coherecross.ledger']=ledger

    @app.errorhandler(CoherenceError)
    def problem(error):
        return {'error':str(error)},error.status

    @app.errorhandler(HTTPException)
    def http_problem(error):
        if request.path.startswith('/api/'):
            return {'error':error.description},error.code
        return error

    @app.after_request
    def optical_response_headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='same-origin'
        response.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        if request.path.startswith('/api'):
            response.headers['Cache-Control']='no-store'
        return response

    @app.get('/')
    def home():
        return send_file(STATIC/'index.html')

    @app.get('/health')
    def health():
        return ledger.health()

    @app.get('/api/originals')
    def originals():
        return {'originals':ledger.originals()}

    @app.post('/api/originals')
    def upload():
        blob,filename=_upload(MAX_COMPRESSED)
        result,created=ledger.upload(blob,filename,request.form.get('note',''),request.form.get('role','camera'))
        return {'original':result,'created':created},201 if created else 200

    @app.post('/api/originals/check')
    def inspect_original_intake():
        blob,filename=_upload(MAX_COMPRESSED)
        report=inspected_original_before_storage(blob,request.form.get('role','camera'),{})
        return {'original_archive_filename':filename,**report}

    @app.get('/api/examples')
    def examples():
        options=[]
        for identity,(filename,label) in DEMO_INDEX.items():
            if (DEMO_DIR/filename).is_file():
                options.append({'id':identity,'title':label,'simulated':True})
        return {'examples':options}

    @app.post('/api/examples/<identity>')
    def demo(identity):
        if identity not in DEMO_INDEX:
            abort(404)
        filename,label=DEMO_INDEX[identity]
        file=DEMO_DIR/filename
        if not file.is_file():
            abort(404)
        result,created=ledger.upload(file.read_bytes(),filename,'Procedural teaching observation of inert standards.')
        return {'original':result,'created':created},201 if created else 200

    @app.get('/api/originals/<identity>')
    def case(identity):
        meta=ledger.describe(identity)
        if meta['role']=='witness':
            reference=ledger.witness(identity)
            return {'original':meta,'independent_optical_reference_members':list(reference.members),
                    'independent_optical_original_manifest':reference.manifest,'independent_witness_operations':list(WITNESS_OPERATIONS)}
        original=ledger.camera(identity)
        return {'original':meta,'native':original.summary(),'operations':operation_menu(original),
                'witnesses':ledger.associated(identity),'readings':ledger.reading_index(identity)}

    @app.get('/api/originals/<identity>/download')
    def original_download(identity):
        value,meta=ledger.raw(identity)
        return send_file(BytesIO(value),mimetype='application/zip',as_attachment=True,download_name=meta['filename'])

    @app.get('/api/originals/<identity>/verify')
    def verify_original_evidence(identity):
        return ledger.audit_evidence(identity)

    @app.get('/api/originals/<identity>/assets/<path:asset>')
    def archive_original_member(identity,asset):
        summary=ledger.describe(identity)
        source=ledger.camera(identity).source if summary['role']=='camera' else ledger.witness(identity)
        selected=member_name(asset)
        filename=selected.rsplit('/',1)[-1]
        mimetypes={'.png':'image/png','.tif':'image/tiff','.tiff':'image/tiff','.json':'application/json'}
        mime=mimetypes.get(Path(filename).suffix.lower(),'application/octet-stream')
        return send_file(BytesIO(source.asset(selected)),mimetype=mime,as_attachment=request.args.get('download')=='1',
                         download_name=filename,etag=source.signatures[selected])

    @app.post('/api/originals/<identity>/witnesses')
    def witness(identity):
        return {'witnesses':ledger.connect(identity,_json().get('witness'))}

    @app.post('/api/witnesses/<identity>/measure')
    def witness_measure(identity):
        values=_json()
        return measure_original_witness(ledger.witness(identity),values.get('operation'),values.get('controls',{}))

    @app.post('/api/originals/<identity>/measure')
    def measure(identity):
        values=_json()
        return ledger.calculate(identity,values.get('operation'),values.get('controls',{}),values.get('secondary'))

    @app.get('/api/readings/<identity>')
    def reading(identity):
        return ledger.read(identity)

    @app.get('/api/readings/<identity>/figure')
    def reading_figure(identity):
        selected=ledger.read(identity)
        measured=selected['calculated']
        camera=ledger.camera(measured['native_camera_ID'])
        raw=optical_png(camera,measured,measured['original_measurement_settings'])
        return send_file(BytesIO(raw),mimetype='image/png',as_attachment=request.args.get('download')=='1',download_name=f'{identity}.png')

    @app.get('/api/readings/<identity>/table')
    def reading_table(identity):
        selected=ledger.read(identity)
        raw=optical_measurement_csv(selected,request.args.get('list'))
        return send_file(BytesIO(raw),mimetype='text/csv',as_attachment=True,download_name=f'{identity}.csv')

    @app.post('/api/readings/<identity>/verify')
    def replay_saved_reading(identity):
        return verify_saved_optical_replay(ledger,identity,_json().get('controls',{}))

    @app.post('/api/originals/<identity>/readings')
    def save(identity):
        selected=_json()
        reading,created=ledger.save(identity,selected.get('operation'),selected.get('controls',{}),
                                    selected.get('secondary'),selected.get('title'))
        return {'reading':reading,'created':created},201 if created else 200

    @app.get('/api/originals/<identity>/package')
    def exchange(identity):
        requested=request.args.getlist('reading') or None
        raw=package(ledger,identity,requested)
        return send_file(BytesIO(raw),mimetype='application/zip',as_attachment=True,download_name=f'{identity}-spectral-case.zip')

    @app.post('/api/packages/check')
    def check_exchange():
        raw,filename=_upload(MAX_PORTABLE)
        return inspect_package(raw).verification()

    @app.post('/api/packages')
    def restore_exchange():
        raw,filename=_upload(MAX_PORTABLE)
        return restore(ledger,raw)

    return app


if __name__=='__main__':
    create_app().run(host=os.environ.get('COHERECROSS_HOST','127.0.0.1'),port=int(os.environ.get('COHERECROSS_PORT','8080')),
                     threaded=True,use_reloader=False)
