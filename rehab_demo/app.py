import shutil
import threading
import uuid
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

HERE = Path(__file__).resolve().parent
JOBS = HERE / 'jobs'
CAMERAS = ['cam0', 'cam1', 'cam2', 'cam3', 'cam4']
MAX_BYTES = 60 * 1024 * 1024
JOINTS = ['left_knee', 'right_knee', 'left_elbow', 'right_elbow']

app = FastAPI()
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.mount('/static', StaticFiles(directory=HERE / 'static'), name='static')
for folder in ('data', 'videos'):
    (HERE / folder).mkdir(exist_ok=True)
app.mount('/data', StaticFiles(directory=HERE / 'data'), name='data')
app.mount('/videos', StaticFiles(directory=HERE / 'videos'), name='videos')
jobs = {}
busy = threading.Lock()


@app.get('/')
def index():
    return FileResponse(HERE / 'static' / 'index.html')


def run(job, folder, videos, joint, rgb, fast):
    import live

    def report(progress, message):
        jobs[job].update(progress=progress, message=message)

    with busy:
        try:
            if rgb:
                live.analyze_rgb(folder, videos['cam0'], joint, report, fast)
            else:
                live.analyze(folder, videos, joint, report)
            jobs[job].update(done=True, data_url=f'/api/jobs/{job}/result.json', video_url=f'/api/jobs/{job}/mosaic.mp4')
        except Exception as error:
            jobs[job].update(error=str(error))


@app.post('/api/analyze')
async def analyze(request: Request):
    form = await request.form()
    joint = form.get('joint') if form.get('joint') in JOINTS else None
    rgb = form.get('rgb') == '1'
    fast = form.get('masks') != 'densepose'
    job = uuid.uuid4().hex[:12]
    folder = JOBS / job
    folder.mkdir(parents=True)
    videos = {}
    for cam in CAMERAS:
        upload = form.get(cam)
        if upload is None or not getattr(upload, 'filename', ''):
            continue
        content = await upload.read()
        if len(content) > MAX_BYTES:
            shutil.rmtree(folder)
            return JSONResponse({'error': f'{cam}: файл більший за 60 МБ'})
        (folder / f'{cam}.mp4').write_bytes(content)
        videos[cam] = folder / f'{cam}.mp4'
    if not videos:
        shutil.rmtree(folder)
        return JSONResponse({'error': 'Не додано жодного відео'})
    if rgb and list(videos) != ['cam0']:
        shutil.rmtree(folder)
        return JSONResponse({'error': 'Для RGB-відео додай одне відео'})
    waiting = 'Чекаю в черзі…' if busy.locked() else 'Починаю…'
    jobs[job] = dict(progress=0.0, message=waiting, done=False, error=None)
    threading.Thread(target=run, args=(job, folder, videos, joint, rgb, fast), daemon=True).start()
    return {'job': job}


@app.get('/api/jobs/{job}')
def status(job: str):
    return jobs.get(job, {'error': 'Задачу не знайдено'})


@app.get('/api/jobs/{job}/{name}')
def result(job: str, name: str):
    if job not in jobs or name not in ('result.json', 'mosaic.mp4'):
        return JSONResponse({'error': 'Не знайдено'}, status_code=404)
    return FileResponse(JOBS / job / name)
