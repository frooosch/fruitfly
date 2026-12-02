"""SYNQ Neural Lab local server (stdlib only). Run: .venv/bin/python server.py  ->  http://127.0.0.1:8765"""
import csv
import io
import json
import re
import subprocess
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np

import engine as E
import experiment as X

ROOT = Path(__file__).parent
VID, RES = ROOT / 'data' / 'videos', ROOT / 'data' / 'results'
VID.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
ID = re.compile(r'^[0-9a-f]{12}$')
MAX_UPLOAD = 4 << 30
AUDIO = ('.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.opus')
# filled waveform, white on black, 20 fps: loud hits light up large parts of the fly's 9x16 eye grid
VISUALIZER = '[0:a]showwaves=s=640x360:mode=cline:rate=20:colors=white:scale=sqrt,format=yuv420p[v]'
JOBS, RUN_LOCK = {}, threading.Lock()


def load_features(vid):
    z = np.load(VID / f'{vid}.features.npz')
    f = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}  # scalars (fps, n, bpm…) as numbers
    f['fps'], f['n'] = int(f['fps']), int(f['n'])
    f['duration'] = f['n'] / f['fps']
    return f


def meta(vid):
    return json.loads((VID / f'{vid}.json').read_text())


def dump_result(out):
    """JSON for the browser: NaN/inf (e.g. a cue too close to the start to have a baseline) become null."""
    txt = json.dumps(out, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return json.dumps(json.loads(txt, parse_constant=lambda c: None))


def run_job(job, vid, events, params):
    with RUN_LOCK:  # ponytail: one simulation batch at a time; they already use all cores
        try:
            job.update(state='running', t0=time.time())
            out = X.run(load_features(vid), events, params,
                        progress=lambda p, m='': job.update(progress=round(p, 3), msg=m))
            out.update(video_id=vid, video_name=meta(vid)['name'], job_id=job['id'],
                       created=time.strftime('%Y-%m-%d %H:%M:%S'))
            (RES / f"{job['id']}.json").write_text(dump_result(out))
            job.update(state='done', progress=1.0)
        except Exception as e:
            traceback.print_exc()
            job.update(state='error', error=f'{type(e).__name__}: {e}')


def metrics_csv(r):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['condition', 'label', 'metric', 'group', 'mean', 'sd'])
    for c, m in r['metrics'].items():
        for k in ('total_spikes', 'active_neurons', 'mean_rate', 'synq_drive', 'movie_drive'):
            w.writerow([c, m['label'], k, '', m[k]['mean'], m[k]['sd']])
        for k in ('group_rate', 'evoked_at_own_stim', 'evoked_at_movie_events'):
            for g, v in m[k].items():
                w.writerow([c, m['label'], k, g, v and v['mean'], v and v['sd']])
    for g, v in (r.get('latency_ms') or {}).items():
        w.writerow(['B-A', '', 'latency_ms', g, v, ''])
    for g, v in (r.get('sync_effect_at_movie_events') or {}).items():
        w.writerow(['B-C', '', 'sync_effect_hz', g, v, ''])
    for g, v in (r.get('integration') or {}).items():
        w.writerow(['B vs A+S', '', 'integration_index', g, v and v['mean'], v and v['sd']])
    return buf.getvalue()


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT / 'static'), **k)

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body_json(self):
        return json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')

    def do_GET(self):
        p = self.path.split('?')[0]
        try:
            if p == '/api/meta':
                v = ROOT / 'validation.json'
                return self.send_json(dict(event_types=E.EVENT_TYPES, conditions=X.CONDITIONS, defaults=X.DEFAULTS,
                                           gains=E.GAIN, validation=json.loads(v.read_text()) if v.exists() else None))
            if p == '/api/videos':
                vids = sorted((json.loads(f.read_text()) for f in VID.glob('*.json')), key=lambda m: -m['uploaded'])
                return self.send_json(vids)
            if p.startswith('/api/video/'):
                vid = p.split('/')[3]
                assert ID.match(vid)
                return self.send_json(dict(meta(vid), features=E.public(load_features(vid))))
            if p.startswith('/api/job/'):
                job = JOBS.get(p.split('/')[3])
                return self.send_json(job or {'state': 'unknown'}, 200 if job else 404)
            if p == '/api/results':
                out = []
                for f in sorted(RES.glob('*.json'), key=lambda f: -f.stat().st_mtime):
                    r = json.loads(f.read_text())
                    out.append(dict(job_id=r['job_id'], video_id=r['video_id'], video_name=r['video_name'],
                                    created=r['created'], params={k: r['params'][k] for k in ('model', 'trials', 'max_seconds', 't_start', 'intensity')}))
                return self.send_json(out)
            m = re.match(r'^/api/results/([0-9a-f]{12})\.(json|csv)$', p)
            if m:
                f = RES / f'{m[1]}.json'
                if m[2] == 'json':
                    b = f.read_bytes()
                    ctype = 'application/json'
                else:
                    b = metrics_csv(json.loads(f.read_text())).encode()
                    ctype = 'text/csv'
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                if 'download' in self.path:
                    self.send_header('Content-Disposition', f'attachment; filename="synq_{m[1]}.{m[2]}"')
                self.send_header('Content-Length', str(len(b)))
                self.end_headers()
                return self.wfile.write(b)
            if p == '/api/brain_points':
                pts, extent = X.brain_points()
                return self.send_json(dict(points=pts, extent=extent))
            if p.startswith('/media/'):
                return self.send_media(p.split('/')[2])
        except (FileNotFoundError, AssertionError, IndexError):
            return self.send_json({'error': 'not found'}, 404)
        if p == '/':
            self.path = '/index.html'
        return super().do_GET()

    def send_media(self, vid):
        assert ID.match(vid)
        f = next(VID.glob(f'{vid}.video.*'))
        size = f.stat().st_size
        rng = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        a, b = 0, size - 1
        if rng:
            a = int(rng[1]) if rng[1] else size - int(rng[2])
            b = int(rng[2]) if rng[1] and rng[2] else size - 1
            b = min(b, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header('Content-Type', {'.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime',
                                          '.m4v': 'video/mp4'}.get(f.suffix.lower(), 'application/octet-stream'))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(b - a + 1))
        if rng:
            self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        self.end_headers()
        with f.open('rb') as fh:
            fh.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_POST(self):
        p = self.path.split('?')[0]
        if p == '/api/upload':
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= MAX_UPLOAD:
                return self.send_json({'error': 'empty or too large'}, 413)
            name = Path(urllib.parse.unquote(self.headers.get('X-Filename', 'video.mp4'))).name[:200]
            sfx = Path(name).suffix.lower()
            ext = sfx if sfx in ('.mp4', '.mov', '.m4v', '.webm', '.mkv', '.avi') + AUDIO else '.mp4'
            vid = uuid.uuid4().hex[:12]
            path = VID / f'{vid}.video{ext}'
            with path.open('wb') as fh:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            playable = ext in ('.mp4', '.m4v', '.webm', '.mov')
            if ext in AUDIO:  # music: the fly watches a waveform visualizer while it hears the track
                out = VID / f'{vid}.video.mp4'
                ok = subprocess.run([E.FFMPEG, '-v', 'error', '-i', str(path), '-filter_complex', VISUALIZER, '-map', '[v]',
                                     '-map', '0:a', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
                                     str(out)]).returncode == 0
                path.unlink()
                if not ok:
                    return self.send_json({'error': 'could not decode the audio file'}, 400)
                return self.ingest(vid, out, name)
            if not playable:  # transcode for the browser player; features still come from the original
                out = VID / f'{vid}.video.mp4'
                ok = subprocess.run([E.FFMPEG, '-v', 'error', '-i', str(path), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                     '-c:a', 'aac', str(out)]).returncode == 0
                src, path = path, out
                if ok:
                    src.rename(VID / f'{vid}.orig{ext}')
            return self.ingest(vid, path, name)
        if p == '/api/fetch_url':
            url = str(self.body_json().get('url', '')).strip()
            if not re.match(r'^https?://\S+$', url):
                return self.send_json({'error': 'paste a full http(s) link'}, 400)
            vid = uuid.uuid4().hex[:12]
            try:
                name = fetch_url(url, vid)
            except Exception as e:
                for f in VID.glob(f'{vid}.*'):
                    f.unlink()
                return self.send_json({'error': f'could not download: {e}'}, 400)
            return self.ingest(vid, VID / f'{vid}.video.mp4', name)
        if p.startswith('/api/video/') and p.endswith('/events'):
            vid = p.split('/')[3]
            if not ID.match(vid):
                return self.send_json({'error': 'bad id'}, 400)
            m = meta(vid)
            m['events'] = [e for e in self.body_json() if e.get('type') in E.EVENT_TYPES]
            (VID / f'{vid}.json').write_text(json.dumps(m))
            return self.send_json(m)
        if p == '/api/run':
            b = self.body_json()
            vid = b.get('video_id', '')
            if not ID.match(vid) or not (VID / f'{vid}.json').exists():
                return self.send_json({'error': 'unknown video'}, 400)
            events = [e for e in b.get('events', []) if e.get('type') in E.EVENT_TYPES and e['end'] > e['start']]
            prm = {k: b['params'][k] for k in X.DEFAULTS if k in b.get('params', {})}
            prm['trials'] = int(min(max(int(prm.get('trials', 2)), 1), 5))
            prm['max_seconds'] = float(min(max(float(prm.get('max_seconds', 20)), 2), 60))
            if prm.get('model', 'stabilized') not in X.MODELS:
                return self.send_json({'error': 'unknown model'}, 400)
            job = dict(id=uuid.uuid4().hex[:12], state='queued', progress=0, msg='waiting for previous run')
            JOBS[job['id']] = job
            threading.Thread(target=run_job, args=(job, vid, events, prm), daemon=True).start()
            return self.send_json(job)
        self.send_json({'error': 'not found'}, 404)

    def ingest(self, vid, path, name):
        try:
            feat = E.extract_features(path)
        except Exception as e:
            path.unlink(missing_ok=True)
            return self.send_json({'error': f'could not decode video: {e}'}, 400)
        np.savez(VID / f'{vid}.features.npz', **feat)
        m = dict(id=vid, name=name, duration=feat['duration'], uploaded=time.time(),
                 bpm=feat['bpm'] if feat['beat_strength'] >= E.BEAT_MIN else None, events=E.detect_events(feat))
        (VID / f'{vid}.json').write_text(json.dumps(m))
        return self.send_json(dict(m, features=E.public(feat)))


def fetch_url(url, vid):
    """Download a video page link (YouTube, Vimeo, direct .mp4 …) as {vid}.video.mp4 via yt-dlp. Returns its title."""
    import yt_dlp
    opts = dict(outtmpl=str(VID / f'{vid}.video.%(ext)s'), noplaylist=True, quiet=True, no_warnings=True,
                format='bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/b',
                merge_output_format='mp4', ffmpeg_location=E.FFMPEG,
                max_filesize=MAX_UPLOAD, match_filter=yt_dlp.utils.match_filter_func('duration < 3600'))
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
    out = VID / f'{vid}.video.mp4'
    if not out.exists():  # ponytail: odd container from a direct link -> transcode once
        src = next(VID.glob(f'{vid}.video.*'))
        subprocess.run([E.FFMPEG, '-v', 'error', '-i', str(src), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(out)], check=True)
        src.unlink()
    return (info.get('title') or 'video')[:200]


if __name__ == '__main__':
    X.brain_points()  # warm cache
    print('SYNQ Neural Lab on http://127.0.0.1:8765')
    ThreadingHTTPServer(('127.0.0.1', 8765), H).serve_forever()
