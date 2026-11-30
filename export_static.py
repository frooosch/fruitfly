"""Export a read-only demo of the dashboard for static hosting (Vercel, GitHub Pages, ...).

The live lab needs the Python server (simulation, ffmpeg, 518 MB of connectome data). A static host can only show
runs that were already computed, so this copies the dashboard plus selected saved runs into public/ as plain files.
vercel.json maps the dashboard's /api/... and /media/... URLs onto them.

    .venv/bin/python export_static.py                 # the synthetic sample run(s)
    .venv/bin/python export_static.py <job_id> ...    # specific runs (only publish videos you have the rights to)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import engine as E
import experiment as X
from server import RES, VID, load_features, meta, metrics_csv

ROOT = Path(__file__).parent
OUT = ROOT / 'public'


def main(job_ids):
    runs = [json.loads((RES / f'{j}.json').read_text()) for j in job_ids]
    if not runs:
        sys.exit('no runs to export')
    shutil.rmtree(OUT, ignore_errors=True)
    snap = OUT / 'snap'
    for d in ('video', 'results', 'media'):
        (snap / d).mkdir(parents=True)
    shutil.copytree(ROOT / 'static', OUT, dirs_exist_ok=True)

    w = lambda p, obj: (snap / p).write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    v = ROOT / 'validation.json'
    w('meta.json', dict(event_types=E.EVENT_TYPES, conditions=X.CONDITIONS, defaults=X.DEFAULTS, gains=E.GAIN,
                        validation=json.loads(v.read_text()) if v.exists() else None, static=True))
    pts, extent = X.brain_points()
    w('brain_points.json', dict(points=pts, extent=extent))

    vids = list(dict.fromkeys(r['video_id'] for r in runs))  # first run given opens first
    w('videos.json', [meta(i) for i in vids])
    for i in vids:
        w(f'video/{i}.json', dict(meta(i), features=E.public(load_features(i))))
        shutil.copy(next(VID.glob(f'{i}.video.*')), snap / 'media' / f'{i}.mp4')  # ponytail: assumes mp4/webm-playable source
    w('results.json', [dict(job_id=r['job_id'], video_id=r['video_id'], video_name=r['video_name'], created=r['created'],
                            params={k: r['params'][k] for k in ('model', 'trials', 'max_seconds', 't_start', 'intensity')}) for r in runs])
    for r in runs:
        shutil.copy(RES / f"{r['job_id']}.json", snap / 'results' / f"{r['job_id']}.json")
        (snap / 'results' / f"{r['job_id']}.csv").write_text(metrics_csv(r))
    size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6
    print(f'exported {len(runs)} run(s), {len(vids)} video(s) to {OUT} ({size:.1f} MB)')


if __name__ == '__main__':
    ids = sys.argv[1:] or [json.loads(f.read_text())['job_id'] for f in RES.glob('*.json')
                           if json.loads(f.read_text())['video_name'].startswith('synthetic_test_scene')]
    main(ids)
    # self-check: every URL the dashboard requests resolves to a file
    for p in ('index.html', 'app.js', 'stage.js', 'snap/meta.json', 'snap/videos.json', 'snap/results.json', 'snap/brain_points.json'):
        assert (OUT / p).exists(), p
    assert json.loads((OUT / 'snap/meta.json').read_text())['static'] is True
    print('export OK')
