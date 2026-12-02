"""Run the SYNQ conditions on the whole-brain model and analyse the spikes.

A  control         movie only
B  SYNQ synced     movie + band commands at the annotated times
C  SYNQ unsynced   movie + the same band signal circularly shifted in time (identical total stimulation)
D  SYNQ excessive  movie + band signal x gain, plus a constant background vibration
S  SYNQ alone      band commands without the movie (control needed to test additivity / multisensory integration)

The movie's Poisson draws are identical in every condition for a given trial seed (movie channels come first and
every channel is always present, with zero rate when off), so differences between conditions come from SYNQ alone.
"""
import base64
import subprocess
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd

import engine as E
from sim import DATA, MODELS, Brain, load_connectome

CONDITIONS = {
    'A': 'Control (movie only)',
    'B': 'SYNQ synchronized',
    'C': 'SYNQ unsynchronized',
    'D': 'SYNQ excessive',
    'S': 'SYNQ alone (no movie)',
}
MOVIE, SYNQ = ('visual_on', 'visual_off', 'auditory'), ('touch', 'warm', 'cold')
DEFAULTS = dict(t_start=0.0, max_seconds=20.0, trials=2, intensity=1.0, shift_s=None, excess_gain=2.5,
                excess_background=0.3, seed=1, model='stabilized')
MAP_BIN_S = 0.25


@lru_cache(1)
def _pops():
    return E.populations()


@lru_cache(2)
def _brain(model):
    pops = _pops()
    return Brain(np.concatenate([p.idx.to_numpy() for p in pops.values()]), model)


@lru_cache(1)
def groups():
    """Analysis groups, defined from connectivity only (before any simulation)."""
    pops = _pops()
    ids, pre, post, w = load_connectome()
    n = len(ids)
    syn = np.abs(w)
    inputs = {k: np.unique(v.idx.to_numpy()) for k, v in pops.items()}
    all_in = np.zeros(n, bool)
    all_in[np.concatenate(list(inputs.values()))] = True

    def targets(src, min_syn=5):
        m = np.zeros(n, bool)
        m[src] = True
        s = pd.Series(syn[m[pre]]).groupby(post[m[pre]]).sum()
        t = s[s >= min_syn].index.to_numpy()
        return t[~all_in[t]]

    g = {f'in:{k}': v for k, v in inputs.items()}
    g['2nd:visual'] = targets(np.r_[inputs['visual_on'], inputs['visual_off']])
    g['2nd:auditory'] = targets(inputs['auditory'])
    g['2nd:touch'] = targets(inputs['touch'])
    g['2nd:thermo'] = targets(np.r_[inputs['warm'], inputs['cold']])
    movie2 = np.union1d(np.union1d(g['2nd:visual'], g['2nd:auditory']), targets(np.r_[g['2nd:visual'], g['2nd:auditory']]))
    synq2 = np.union1d(np.union1d(g['2nd:touch'], g['2nd:thermo']), targets(np.r_[g['2nd:touch'], g['2nd:thermo']]))
    g['integrators'] = np.intersect1d(movie2, synq2)   # within 2 synapses of both movie and SYNQ inputs
    a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', usecols=['root_id', 'super_class'])
    sc = pd.Series(a.super_class.values, index=a.root_id).reindex(ids).to_numpy()
    for k in ('central', 'visual_projection', 'descending', 'motor'):
        g[f'class:{k}'] = np.flatnonzero(sc == k)
    return {k: v.astype(np.int64) for k, v in g.items()}


def raster_sample(per_group=25):
    """Fixed neurons for the raster plot, chosen from structure (seeded), not from activity."""
    rng = np.random.default_rng(0)
    keys = ['in:visual_on', 'in:auditory', 'in:touch', 'in:warm', 'in:cold', '2nd:visual', '2nd:auditory',
            '2nd:touch', '2nd:thermo', 'integrators', 'class:descending', 'class:motor']
    out = []
    for k in keys:
        v = groups()[k]
        out += [(k, int(i)) for i in rng.choice(v, min(per_group, len(v)), replace=False)]
    return out


# ------------------------------------------------------------------ stimulus per condition
def shifted(cmds, shift_s, dur):
    """Condition C: every command moved by the same circular shift; commands crossing the end wrap around."""
    out = []
    for c in cmds:
        t = (c['t'] + shift_s) % dur
        first = min(c['duration'], dur - t)
        out.append(dict(c, t=round(t, 3), duration=round(first, 3)))
        if c['duration'] - first > 1e-6:
            out.append(dict(c, t=0.0, duration=round(c['duration'] - first, 3)))
    return out


def band_for(cond, vib, temp, prm):
    if cond == 'A':
        return 0 * vib, 0 * temp
    if cond in ('B', 'S'):
        return vib, temp
    if cond == 'C':  # same signal as B; the neural drive is circularly shifted in _job (exactly equal stimulation)
        return vib, temp
    if cond == 'D':
        return np.clip(vib * prm['excess_gain'] + prm['excess_background'], 0, None), temp * prm['excess_gain']
    raise ValueError(cond)


def _job(args):
    cond, trial, feat, vib, temp, prm = args
    pops, brain, grp = _pops(), _brain(prm['model']), groups()
    v, t = band_for(cond, vib, temp, prm)
    ch = E.neural_channels(feat, v, t, pops)
    if cond == 'C':
        ch = [(i, np.roll(r, prm['shift_bins'], axis=0)) if k in SYNQ else (i, r) for (i, r), k in zip(ch, MOVIE + SYNQ)]
    if cond == 'S':
        ch = [(i, r * 0) if k in MOVIE else (i, r) for (i, r), k in zip(ch, ('visual_on', 'visual_off', 'auditory') + SYNQ)]
    dur_ms = len(vib) * E.BIN_MS
    t0 = time.time()
    drive = {k: float(r.sum() * E.BIN_MS / 1000) for (_, r), k in zip(ch, MOVIE + SYNQ)}  # expected input spikes
    st, si = brain.run(ch, dur_ms, E.BIN_MS, seed=prm['seed'] + trial)
    wall = time.time() - t0
    nb = len(vib)
    dt = brain.p['dt']
    b10 = np.minimum((st * dt / E.BIN_MS).astype(np.int64), nb - 1)
    # group rates, Hz per neuron, 10 ms bins
    rates = {}
    for k, idx in grp.items():
        m = np.isin(si, idx)
        rates[k] = np.bincount(b10[m], minlength=nb) / len(idx) / (E.BIN_MS / 1000)
    per_neuron = np.bincount(si, minlength=brain.N_all)
    # brain-map counts per active neuron per 250 ms
    bm = np.minimum((st * dt / 1000 / MAP_BIN_S).astype(np.int64), int(np.ceil(nb * E.BIN_MS / 1000 / MAP_BIN_S)) - 1)
    act = np.flatnonzero(per_neuron)
    pos = np.searchsorted(act, si)
    nmb = bm.max() + 1 if len(bm) else 1
    mapc = np.zeros((len(act), nmb), np.uint16)
    np.add.at(mapc, (pos, bm), 1)
    sample = raster_sample()
    sidx = np.array([i for _, i in sample])
    m = np.isin(si, sidx)
    lut = {n: j for j, n in enumerate(sidx)}
    raster = [[round(float(t_), 1) for t_ in np.sort(st[m][si[m] == n]) * dt] for n in sidx] if trial == 0 else None
    input_spikes = {k: int(np.isin(si, grp[f'in:{k}']).sum()) for k in MOVIE + SYNQ}
    return dict(cond=cond, trial=trial, wall=wall, rates=rates, per_neuron=per_neuron, map_idx=act,
                map_counts=mapc, raster=raster, n_spikes=len(st), input_spikes=input_spikes, drive=drive)


# ------------------------------------------------------------------ analysis
def _window(r, onsets, a, b):
    """Mean of r over [onset+a, onset+b) seconds for each onset (10 ms bins)."""
    out = []
    for t in onsets:
        i, j = int((t + a) * 100), int((t + b) * 100)
        if i >= 0 and j <= len(r) and j > i:
            out.append(r[i:j].mean())
    return np.array(out)


def evoked(r, onsets, pre=0.5, post=0.5):
    onsets = [t for t in onsets if t - pre >= 0 and int((t + post) * 100) <= len(r)]
    x = _window(r, onsets, 0, post) - _window(r, onsets, -pre, 0)
    return float(x.mean()) if len(x) else float('nan')


def latency(diff, onsets, max_s=0.5):
    """First 10 ms bin after onset where the condition difference (B-A) exceeds 3 SD of its pre-onset noise
    and 0.5 Hz. Averaged over events. None if never."""
    segs = [diff[int(t * 100) - 50:int(t * 100) + int(max_s * 100)] for t in onsets
            if int(t * 100) >= 50 and int(t * 100) + int(max_s * 100) <= len(diff)]
    if not segs:
        return None
    m = np.mean(segs, 0)
    base, post = m[:50], m[50:]
    thr = max(3 * base.std(), 0.5) + base.mean()
    hit = np.flatnonzero(post > thr)
    return round(float(hit[0] * E.BIN_MS), 1) if len(hit) else None


def cue_times(events):
    """Moments the brain's response is measured at: each cue's start, and for a music beat every bar (4 beats)."""
    t = set()
    for e in events:
        t.add(round(e['start'], 3))
        if e['type'] == 'beat' and e.get('bpm'):
            bar = 4 * 60 / float(e['bpm'])
            t.update(round(float(x), 3) for x in np.arange(e['start'] + bar, e['end'] - 1e-6, bar))
    return sorted(t)


def analyse(res, events, cmds, prm, feat, vib, temp):
    conds = list(dict.fromkeys(r['cond'] for r in res))
    trials = sorted({r['trial'] for r in res})
    G = list(groups())
    R = {c: {g: np.mean([r['rates'][g] for r in res if r['cond'] == c], 0) for g in G} for c in conds}
    Rt = {c: {g: [r['rates'][g] for r in res if r['cond'] == c] for g in G} for c in conds}
    synq_on = sorted({c['t'] for c in cmds})
    movie_on = cue_times(events)
    dur = len(vib) * E.BIN_MS / 1000
    c_on = sorted({c['t'] for c in shifted(cmds, prm['shift_s_used'], dur)})

    def ms(vals):
        v = np.array(vals, float)
        return dict(mean=round(float(np.nanmean(v)), 3), sd=round(float(np.nanstd(v)), 3)) if len(v) else None

    metrics = {}
    for c in conds:
        runs = [r for r in res if r['cond'] == c]
        own = c_on if c == 'C' else synq_on
        metrics[c] = dict(
            label=CONDITIONS[c],
            total_spikes=ms([r['n_spikes'] for r in runs]),
            active_neurons=ms([(r['per_neuron'] > 0).sum() for r in runs]),
            mean_rate=ms([r['n_spikes'] / dur / len(r['per_neuron']) for r in runs]),
            synq_input_spikes=ms([sum(r['input_spikes'][k] for k in SYNQ) for r in runs]),
            synq_drive=ms([sum(r['drive'][k] for k in SYNQ) for r in runs]),
            movie_drive=ms([sum(r['drive'][k] for k in MOVIE) for r in runs]),
            group_rate={g: ms([x.mean() for x in Rt[c][g]]) for g in G},
            evoked_at_own_stim={g: ms([evoked(x, own) for x in Rt[c][g]]) for g in G},
            evoked_at_movie_events={g: ms([evoked(x, movie_on) for x in Rt[c][g]]) for g in G},
        )
    out = dict(metrics=metrics)
    # latency of SYNQ effect: B vs A (same movie draws, so B-A isolates SYNQ)
    if 'A' in R and 'B' in R:
        out['latency_ms'] = {g: latency(R['B'][g] - R['A'][g], synq_on) for g in G}
        out['modulated_neurons'] = {}
        pa = np.mean([r['per_neuron'] for r in res if r['cond'] == 'A'], 0) / dur
        for c in conds:
            if c == 'A':
                continue
            pc = np.mean([r['per_neuron'] for r in res if r['cond'] == c], 0) / dur
            out['modulated_neurons'][c] = dict(up=int((pc - pa > 1).sum()), down=int((pa - pc > 1).sum()))
    # multisensory integration index at movie events: (B - (A + S)) relative to (A + S), in evoked responses
    if all(k in R for k in 'ABS'):
        out['integration'] = {}
        for g in G:
            vals = []
            for i in range(len(trials)):
                a_, b_, s_ = (evoked(Rt[k][g][i], movie_on) for k in 'ABS')
                if np.isfinite([a_, b_, s_]).all() and abs(a_ + s_) > 1e-6:
                    vals.append((b_ - (a_ + s_)) / abs(a_ + s_))
            out['integration'][g] = ms(vals) if vals else None
    # synchrony effect: response at the movie events with synced vs shifted band
    if 'B' in R and 'C' in R:
        out['sync_effect_at_movie_events'] = {
            g: round(evoked(R['B'][g], movie_on) - evoked(R['C'][g], movie_on), 3) for g in G}
    # saturation: output gain per SYNQ input spike, B vs D (does extra stimulation still pass through?)
    if all(k in metrics for k in 'ABD'):
        def gain(c, g):
            d_out = (metrics[c]['group_rate'][g]['mean'] - metrics['A']['group_rate'][g]['mean'])
            d_in = metrics[c]['synq_drive']['mean']
            return round(d_out / d_in * 1e3, 4) if d_in else None
        out['gain_per_1000_input_spikes'] = {c: {g: gain(c, g) for g in ('2nd:touch', '2nd:thermo', 'integrators',
                                                                          'class:descending')} for c in 'BD'}
    # adaptation: response of 2nd-order touch neurons to successive vibration commands (B)
    if 'B' in R:
        vib_on = [c['t'] for c in cmds if c['stim'] == 'vibration']
        out['adaptation_touch2'] = [round(evoked(R['B']['2nd:touch'], [t], 0.2, 0.3), 2) for t in vib_on]
    # event-locked averages for plotting (-0.5..+1.5 s), 50 ms bins
    ela = {}
    for c in conds:
        ela[c] = {}
        for g in ('integrators', '2nd:touch', '2nd:thermo', 'class:descending'):
            segs = [R[c][g][int(t * 100) - 50:int(t * 100) + 150] for t in movie_on
                    if int(t * 100) >= 50 and int(t * 100) + 150 <= len(R[c][g])]
            ela[c][g] = np.round(np.mean(segs, 0).reshape(-1, 5).mean(1), 2).tolist() if segs else []
    out['event_locked'] = ela
    out['rates_50ms'] = {c: {g: np.round(R[c][g].reshape(-1, 5).mean(1) if len(R[c][g]) % 5 == 0
                                          else R[c][g][:len(R[c][g]) // 5 * 5].reshape(-1, 5).mean(1), 2).tolist()
                             for g in G} for c in conds}
    out['group_sizes'] = {g: int(len(v)) for g, v in groups().items()}
    return out


def brain_map(res):
    """Per condition (trial 0): active neuron indices + counts per 250 ms, base64 uint16."""
    out = {}
    for r in res:
        if r['trial'] != 0:
            continue
        out[r['cond']] = dict(idx=base64.b64encode(r['map_idx'].astype('<u4').tobytes()).decode(),
                              counts=base64.b64encode(np.ascontiguousarray(r['map_counts']).astype('<u2').tobytes()).decode(),
                              n_bins=int(r['map_counts'].shape[1]))
    return out


@lru_cache(1)
def brain_points():
    """Soma (or representative point) of every neuron in the model as uint16 x,y,z (one shared scale, so shape is kept).
    65535 = position unknown. Returns (base64, extent [ex, ey, ez] relative to the largest axis)."""
    ids = load_connectome()[0]
    a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', usecols=['root_id', 'soma_x', 'soma_y', 'soma_z', 'pos_x', 'pos_y', 'pos_z'])
    a = a.set_index('root_id').reindex(ids)
    xyz = np.stack([a[f'soma_{k}'].fillna(a[f'pos_{k}']).to_numpy() for k in 'xyz'], 1) * [4, 4, 40]  # voxels -> nm
    ok = np.isfinite(xyz).all(1)
    lo, hi = np.nanpercentile(xyz[ok], 0.1, 0), np.nanpercentile(xyz[ok], 99.9, 0)
    span = (hi - lo).max()
    q = np.clip((xyz - lo) / span, 0, 1) * 65534
    q[~ok] = 65535
    return base64.b64encode(q.astype('<u2').tobytes()).decode(), ((hi - lo) / span).round(4).tolist()


# ------------------------------------------------------------------ entry point
def fast_cores():
    """Performance cores only. Apple Silicon efficiency cores run this ~3x slower and just add heat and fan noise."""
    try:
        return int(subprocess.run(['sysctl', '-n', 'hw.perflevel0.physicalcpu'], capture_output=True, text=True, check=True).stdout)
    except Exception:  # not macOS
        return max(1, (os.cpu_count() or 2) // 2)


def run(feat_full, events, params=None, conditions='ABCDS', progress=lambda f, msg='': None, workers=None):
    prm = {**DEFAULTS, **(params or {})}
    fps = feat_full['fps']
    i0 = int(prm['t_start'] * fps)
    i1 = min(feat_full['n'], i0 + int(prm['max_seconds'] * fps))
    feat = {k: (v[i0:i1] if isinstance(v, np.ndarray) else v) for k, v in feat_full.items()}
    feat['n'] = i1 - i0
    dur = feat['n'] / fps
    ev = [dict(e, start=round(e['start'] - prm['t_start'], 3), end=round(e['end'] - prm['t_start'], 3))
          for e in events if e['end'] > prm['t_start'] and e['start'] < prm['t_start'] + dur]
    ev = [dict(e, start=max(e['start'], 0), end=min(e['end'], dur)) for e in ev]
    for e in ev:
        e['intensity'] = float(e.get('intensity', 1)) * prm['intensity']
    cmds = E.commands(ev)
    vib, temp = E.band_signals(cmds, dur)
    n = len(vib)
    if prm['shift_s'] is None:  # random circular shift between 25% and 75% of the clip, seeded
        prm['shift_s_used'] = round(float(np.random.default_rng(prm['seed']).uniform(0.25, 0.75) * dur), 2)
    else:
        prm['shift_s_used'] = float(prm['shift_s']) % dur
    prm['shift_bins'] = int(round(prm['shift_s_used'] * 1000 / E.BIN_MS)) % n
    cmds_c = shifted(cmds, prm['shift_s_used'], dur)
    prm['vib_C'], prm['temp_C'] = np.roll(vib, prm['shift_bins']), np.roll(temp, prm['shift_bins'])
    jobs = [(c, t, feat, vib, temp, prm) for t in range(int(prm['trials'])) for c in conditions]
    workers = workers or min(len(jobs), fast_cores())
    progress(0.02, f'running {len(jobs)} whole-brain simulations, {workers} in parallel (~{dur * 3.5 * 1.6 * -(-len(jobs) // workers) / 60:.0f} min)')
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(_job, j) for j in jobs])):
            res.append(fut.result())
            progress(0.05 + 0.9 * (k + 1) / len(jobs), f'{k + 1}/{len(jobs)} simulations done')
    res.sort(key=lambda r: (r['trial'], 'ABCDS'.index(r['cond'])))
    progress(0.96, 'analysing')
    out = analyse(res, ev, cmds, prm, feat, vib, temp)
    sample = raster_sample()
    out.update(
        params={k: v for k, v in prm.items() if k not in ('vib_C', 'temp_C')},
        model=dict(name=f"Shiu et al. 2024 LIF, FlyWire v783 (NumPy port), variant '{prm['model']}'",
                   signs=MODELS[prm['model']]['signs'], **MODELS[prm['model']]['params'],
                   gains=E.GAIN, bin_ms=E.BIN_MS),
        commands_C=cmds_c,
        conditions={c: CONDITIONS[c] for c in conditions},
        events=ev, commands=cmds, duration=dur,
        band=dict(vibration=np.round(vib[::5], 3).tolist(), temperature=np.round(temp[::5], 3).tolist(),
                  vibration_C=np.round(prm['vib_C'][::5], 3).tolist(),
                  temperature_C=np.round(prm['temp_C'][::5], 3).tolist()),
        raster=dict(neurons=[dict(group=g, idx=i) for g, i in sample],
                    spikes={r['cond']: r['raster'] for r in res if r['raster'] is not None}),
        brain_map=dict(bin_s=MAP_BIN_S, **brain_map(res)),
        wall_seconds=round(sum(r['wall'] for r in res), 1),
        populations={k: int(len(v)) for k, v in _pops().items()},
    )
    progress(1.0, 'done')
    return out


if __name__ == '__main__':
    # end-to-end check on the synthetic clip: shorter run, 1 trial
    import sys
    f = E.extract_features(sys.argv[1] if len(sys.argv) > 1 else 'samples/synthetic_test_scene.mp4')
    ev = E.detect_events(f)
    t0 = time.time()
    out = run(f, ev, dict(max_seconds=12, trials=1), progress=lambda p, m='': print(f'{p:.0%} {m}'))
    print(f'{time.time() - t0:.0f} s')
    m = out['metrics']
    for c in m:
        print(c, m[c]['label'], 'spikes', m[c]['total_spikes'], 'synq in', m[c]['synq_input_spikes'],
              'touch2', m[c]['group_rate']['2nd:touch'], 'integr', m[c]['group_rate']['integrators'])
    assert m['A']['synq_input_spikes']['mean'] == 0, 'control must get no SYNQ input'
    assert m['S']['group_rate']['in:visual_on']['mean'] == 0, 'SYNQ-alone must get no movie input'
    va, vb = m['A']['group_rate']['in:visual_on']['mean'], m['B']['group_rate']['in:visual_on']['mean']
    assert abs(va - vb) <= 0.02 * va, 'movie drive must be (near) identical; only recurrent input may differ'
    db, dc = m['B']['synq_drive']['mean'], m['C']['synq_drive']['mean']
    assert abs(db - dc) < 0.05 * db, f'unsynchronized SYNQ must deliver the same stimulation ({db} vs {dc})'
    for k in ('latency_ms', 'integration', 'sync_effect_at_movie_events', 'gain_per_1000_input_spikes', 'adaptation_touch2'):
        print(k, json.dumps(out[k])[:400])
    print('experiment OK')
