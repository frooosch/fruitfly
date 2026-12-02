"""SYNQ translation engine: movie -> features -> events -> wristband commands -> neural input rates.

Every constant below that maps a signal onto a firing rate is an ENGINEERING ASSUMPTION, not a measurement.
They are fixed here, before any experiment, and saved with every result.
"""
import subprocess

import imageio_ffmpeg
import numpy as np
import pandas as pd

from sim import DATA, load_connectome

FPS = 20            # feature frame rate (50 ms bins)
BIN_MS = 10.0       # neural drive resolution
GRID = (9, 16)      # coarse retinotopic grid (rows, cols)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# ---------------------------------------------------------------- features
def extract_features(path):
    """Decode video with ffmpeg into 50 ms feature bins. Pure signal processing, no semantics."""
    h, w = 36, 64
    raw = subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-vf', f'fps={FPS},scale={w}:{h}',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32) / 255
    if len(rgb) < 2:
        raise ValueError('could not decode any video frames')
    gray = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    n = len(gray)
    sr = 8000
    pcm = subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-vn', '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                         capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    hop = sr // FPS
    audio = np.pad(audio, (0, max(0, n * hop - len(audio))))[:n * hop].reshape(n, hop)
    spec = np.abs(np.fft.rfft(audio * np.hanning(hop), axis=1))
    f = np.fft.rfftfreq(hop, 1 / sr)
    band = np.sqrt((spec[:, (f >= 100) & (f <= 1000)] ** 2).mean(1))   # fly auditory (JO-A/B) range
    low = np.sqrt((spec[:, f < 150] ** 2).mean(1))                        # rumble
    logb = np.log(band + 1e-4)
    gh, gw = GRID
    coarse = gray.reshape(n, gh, h // gh, gw, w // gw).mean((2, 4))
    bpm, beat_strength, beat_phase = tempo(audio.ravel(), sr)
    return {
        'bpm': bpm, 'beat_strength': beat_strength, 'beat_phase': beat_phase,
        'fps': FPS, 'n': n, 'duration': n / FPS,
        'luminance': gray.mean((1, 2)),
        'motion': np.r_[0, np.abs(np.diff(gray, axis=0)).mean((1, 2))],
        'warmth': (rgb[..., 0] - rgb[..., 2]).mean((1, 2)),
        'audio_rms': np.sqrt((audio ** 2).mean(1)),
        'audio_band': band,
        'audio_low': low,
        'onset': np.r_[0, np.maximum(np.diff(logb), 0)],
        'coarse': coarse,  # [n, 9, 16] luminance per retinotopic patch
    }


def tempo(audio, sr, lo=70, hi=240):
    """Tempo from the autocorrelation of a 10 ms onset envelope. Returns (bpm, strength 0-1, phase s): strength is
    the normalised autocorrelation peak, high for steady drums, low for speech or film sound; phase is the time of
    the first beat, so band taps land on the drums rather than between them."""
    hop = sr // 100
    m = len(audio) // hop
    if m < 300:  # under 3 s: no reliable tempo
        return 0.0, 0.0, 0.0
    env = np.log(np.sqrt((audio[:m * hop].reshape(m, hop) ** 2).mean(1)) + 1e-4)
    on = np.maximum(np.diff(env), 0)
    on -= on.mean()
    ac = np.correlate(on, on, 'full')[len(on) - 1:]
    if ac[0] <= 0:
        return 0.0, 0.0, 0.0
    lags = np.arange(int(6000 / hi), int(6000 / lo) + 1)
    k = lags[np.argmax(ac[lags])]
    if k in (lags[0], lags[-1]):  # peak on the search edge: no tempo inside the range
        return 0.0, 0.0, 0.0
    h = int(round(k / 2))
    if h - 1 >= lags[0] and ac[h - 1:h + 2].sum() >= 0.7 * ac[k]:  # double tempo almost as strong (its peak can
        k = h - 1 + int(np.argmax(ac[h - 1:h + 2]))                    # split over two 10 ms lags): tap every beat
    y0, y1, y2 = ac[k - 1:k + 2]
    lag = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 < 0 else k  # parabolic peak, sub-10 ms
    # ponytail: plain autocorrelation; may still pick half tempo on sparse drums, which stays on the beat
    grid = np.arange(0, m - 1 - lag, lag)
    phase = max(range(int(np.ceil(lag))), key=lambda f: on[np.round(f + grid).astype(int).clip(0, len(on) - 1)].sum())
    return round(float(6000 / lag), 1), round(float(ac[k] / ac[0]), 3), round(phase / 100, 3)  # onset bins trail the hit by ~10-20 ms; this keeps taps within ~20 ms


def public(feat):
    return {k: (np.round(v, 5).tolist() if isinstance(v, np.ndarray) else v) for k, v in feat.items() if k != 'coarse'}


# ---------------------------------------------------------------- automatic event suggestions
def _z(x):
    return (x - np.median(x)) / (x.std() + 1e-9)


def _segments(mask, min_len, fps=FPS):
    out, start = [], None
    for i, m in enumerate(np.r_[mask, False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len * fps:
                out.append((start / fps, i / fps))
            start = None
    return out


BEAT_MIN = 0.3  # autocorrelation strength above which a clip counts as music with a steady beat


def detect_events(feat):
    """Heuristic event suggestions. Context comes from combining cues (sound onset + visual change + colour),
    not from loudness alone. Users are expected to review and correct them."""
    ev = []
    onset, motion, rms = _z(feat['onset']), _z(feat['motion']), feat['audio_rms']
    loud = np.quantile(rms, 0.8) if rms.any() else 1
    last = -9
    for i in np.argsort(-onset):
        if onset[i] < 3:
            break
        t = i / FPS
        if abs(t - last) < 1 or any(abs(t - e['start']) < 1 for e in ev):
            continue
        near = motion[max(0, i - 2):i + 3].max()
        if near < 1.5:
            continue  # a sound without a visual event: dialogue, music
        kind = 'explosion' if rms[i] >= loud and feat['audio_low'][i] >= np.quantile(feat['audio_low'], 0.8) else 'impact'
        ev.append(dict(type=kind, start=round(t, 2), end=round(t + (0.8 if kind == 'explosion' else 0.3), 2)))
        last = t
    k = FPS * 2
    warm = np.convolve(feat['warmth'], np.ones(k) / k, 'same')
    for a, b in _segments(warm > 0.12, 2):
        ev.append(dict(type='fire', start=round(a, 2), end=round(b, 2)))
    for a, b in _segments(warm < -0.06, 2):
        ev.append(dict(type='cold', start=round(a, 2), end=round(b, 2)))
    k = FPS * 3
    quiet = (np.convolve(feat['motion'], np.ones(k) / k, 'same') < np.quantile(feat['motion'], 0.3)) & \
            (np.convolve(rms, np.ones(k) / k, 'same') < np.quantile(rms, 0.3) + 1e-6)
    for a, b in _segments(quiet, 3):
        ev.append(dict(type='calm', start=round(a, 2), end=round(b, 2)))
    if feat.get('beat_strength', 0) >= BEAT_MIN:  # steady music: the band pulses with the beat while it is loud
        k = FPS
        loud_on = np.convolve(rms, np.ones(k) / k, 'same') > 0.5 * np.median(rms[rms > 0]) if rms.any() else rms > 1
        per, ph = 60 / float(feat['bpm']), float(feat.get('beat_phase', 0))
        for a, b in _segments(loud_on, 2):
            a = ph + np.ceil((a - ph) / per - 0.5) * per  # snap the start onto the nearest beat
            ev.append(dict(type='beat', start=round(max(a, 0), 3), end=round(b, 2), bpm=float(feat['bpm'])))
    for e in ev:
        e.update(source='auto', intensity=1.0)
    return sorted(ev, key=lambda e: e['start'])


# ---------------------------------------------------------------- events -> wristband commands
# pattern, base intensity (0-1), actuator frequency (Hz, recorded but not mapped to neurons), thermal target (deg C vs skin)
EVENT_TYPES = {
    'explosion': dict(pattern='burst', intensity=1.0, freq=60, thermal=1.5, label='Explosion'),
    'impact':    dict(pattern='pulse', intensity=0.7, freq=150, thermal=0.0, label='Impact / hit'),
    'heartbeat': dict(pattern='heartbeat', intensity=0.5, freq=80, thermal=0.0, label='Heartbeat'),
    'suspense':  dict(pattern='ramp', intensity=0.6, freq=100, thermal=-0.5, label='Suspense build-up'),
    'fire':      dict(pattern='none', intensity=0.0, freq=0, thermal=4.0, label='Fire / heat'),
    'cold':      dict(pattern='none', intensity=0.0, freq=0, thermal=-4.0, label='Snow / cold'),
    'calm':      dict(pattern='none', intensity=0.0, freq=0, thermal=0.0, label='Calm (no stimulation)'),
    'touch':     dict(pattern='pulse', intensity=0.6, freq=180, thermal=0.0, label='Human cue: touch'),
    'beat':      dict(pattern='beat', intensity=0.6, freq=120, thermal=0.0, label='Music beat'),
}


def commands(events):
    """Time-aligned wristband commands (the format a real SYNQ band would receive)."""
    out = []
    for e in events:
        t = EVENT_TYPES[e['type']]
        k = float(e.get('intensity', 1.0))
        dur = round(e['end'] - e['start'], 3)
        if t['pattern'] != 'none':
            out.append(dict(t=e['start'], event=e['type'], stim='vibration', pattern=t['pattern'],
                            intensity=round(t['intensity'] * k, 3), freq_hz=t['freq'], duration=dur))
            if t['pattern'] == 'beat':
                out[-1]['bpm'] = float(e.get('bpm') or 120)
        if t['thermal']:
            out.append(dict(t=e['start'], event=e['type'], stim='thermal', target_c=round(t['thermal'] * k, 2),
                            duration=dur))
    return sorted(out, key=lambda c: c['t'])


def band_signals(cmds, duration, peltier_tau=1.5):
    """Physical output of the virtual band at 10 ms: vibration amplitude (0-1) and skin temperature offset (deg C).
    Peltier modelled as a first-order lag (time constant ~1.5 s) - an engineering assumption."""
    dt = BIN_MS / 1000
    n = int(np.ceil(duration / dt))
    t = np.arange(n) * dt
    vib = np.zeros(n, np.float32)
    target = np.zeros(n, np.float32)
    for c in cmds:
        on = (t >= c['t']) & (t < c['t'] + c['duration'])
        u = t[on] - c['t']
        if c['stim'] == 'thermal':
            target[on] += c['target_c']
            continue
        d = max(c['duration'], 1e-3)
        shape = {
            'burst': np.exp(-u / 0.3),
            'pulse': (u < 0.15).astype(float),
            'heartbeat': ((u % (60 / 72) < 0.08) | ((u % (60 / 72) >= 0.25) & (u % (60 / 72) < 0.33))).astype(float),
            'ramp': (0.3 + 0.7 * u / d) * ((u * (1 + 3 * u / d)) % 1 < 0.15),
            'beat': ((u % (60 / c.get('bpm', 120))) < 0.06).astype(float),  # 60 ms tap on every beat
        }[c['pattern']]
        vib[on] = np.maximum(vib[on], c['intensity'] * shape)
    temp = np.zeros(n, np.float32)
    a = dt / peltier_tau
    for i in range(1, n):
        temp[i] = temp[i - 1] + a * (target[i] - temp[i - 1])
    return vib, temp


# ---------------------------------------------------------------- neural input populations (FlyWire)
def populations():
    """Real FlyWire v783 cell types used as entry points. Returns name -> (full indices, annotation rows)."""
    a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', low_memory=False,
                    usecols=['root_id', 'cell_sub_class', 'cell_type', 'side', 'pos_x', 'pos_y'])
    sel = {
        'visual_on':  a.cell_type.isin(['Mi1', 'Tm3']),      # ON pathway (Behnia et al. 2014)
        'visual_off': a.cell_type.isin(['Tm1', 'Tm2']),      # OFF pathway
        'auditory':   a.cell_sub_class.eq('auditory'),       # Johnston's organ A/B neurons
        'touch':      a.cell_sub_class.eq('head bristle') & a.cell_type.ne('BM_Taste') & a.side.eq('left'),
        'warm':       a.cell_type.eq('TRN_VP2'),             # arista hot cells (Gallio et al. 2011)
        'cold':       a.cell_type.isin(['TRN_VP3a', 'TRN_VP3b']),  # arista cold cells
    }
    out = {}
    for k, m in sel.items():
        rows = a[m].copy()
        rows['idx'] = _idx(rows.root_id)
        rows = rows.dropna(subset=['idx'])
        rows['idx'] = rows.idx.astype(int)
        out[k] = rows
    return out


def _idx(root_ids):
    ids = load_connectome()[0]
    return pd.Series(np.arange(len(ids)), index=ids).reindex(root_ids.to_numpy()).to_numpy()


def retinotopy(rows):
    """Approximate visual-field position of each columnar neuron: dorsoventral position -> row,
    the second axis of the medulla sheet -> column; left eye -> left half of the screen. Coarse approximation."""
    r = np.zeros(len(rows), int)
    c = np.zeros(len(rows), int)
    gh, gw = GRID
    for side in ('left', 'right'):
        m = (rows.side == side).to_numpy()
        if not m.any():
            continue
        y = rows.pos_y.to_numpy()[m].argsort().argsort() / m.sum()
        x = rows.pos_x.to_numpy()[m].argsort().argsort() / m.sum()
        if side == 'left':
            x = 1 - x
        r[m] = np.minimum((y * gh).astype(int), gh - 1)
        c[m] = np.minimum((x * gw / 2).astype(int), gw // 2 - 1) + (0 if side == 'left' else gw // 2)
    return r, c


GAIN = dict(visual_max_hz=100, visual_contrast=0.08, audio_max_hz=120,
            touch_max_hz=150, thermo_phasic_hz_per_c_s=40, thermo_tonic_hz_per_c=8, max_hz=250)


def neural_channels(feat, vib, temp, pops, gain=GAIN):
    """Build Poisson rate matrices [bins, neurons] at 10 ms. Movie channels first, SYNQ channels last,
    so the movie's random draws are identical in every condition."""
    n = len(vib)
    per = int(1000 / FPS / BIN_MS)  # 10 ms bins per feature frame

    def up(x):  # 50 ms frames -> 10 ms bins (hold)
        y = np.repeat(x, per, axis=0)
        return y[:n] if len(y) >= n else np.concatenate([y, np.repeat(y[-1:], n - len(y), axis=0)])
    d = np.diff(feat['coarse'], axis=0, prepend=feat['coarse'][:1])  # luminance change per patch per frame
    chans = {}
    for name, sign in (('visual_on', 1), ('visual_off', -1)):
        rows = pops[name]
        r, c = retinotopy(rows)
        drive = np.clip(sign * d[:, r, c] / gain['visual_contrast'], 0, 1) * gain['visual_max_hz']
        chans[name] = up(drive.astype(np.float32))
    band = feat['audio_band']
    ref = np.quantile(band, 0.99) + 1e-6
    a = up(np.clip(band / ref, 0, 1) * gain['audio_max_hz'])
    chans['auditory'] = np.repeat(a[:, None], len(pops['auditory']), 1).astype(np.float32)
    t = np.repeat((np.clip(vib, 0, None) * gain['touch_max_hz'])[:, None], len(pops['touch']), 1)
    chans['touch'] = np.minimum(t, gain['max_hz']).astype(np.float32)
    dT = np.diff(temp, prepend=temp[:1]) / (BIN_MS / 1000)
    for name, s in (('warm', 1), ('cold', -1)):
        rate = np.clip(gain['thermo_phasic_hz_per_c_s'] * s * dT + gain['thermo_tonic_hz_per_c'] * np.maximum(s * temp, 0),
                       0, gain['max_hz'])
        chans[name] = np.repeat(rate[:, None], len(pops[name]), 1).astype(np.float32)
    return [(pops[k].idx.to_numpy(), chans[k]) for k in ('visual_on', 'visual_off', 'auditory', 'touch', 'warm', 'cold')]


if __name__ == '__main__':
    # self-check on a synthetic band signal
    cm = commands([dict(type='explosion', start=1.0, end=1.8), dict(type='fire', start=2, end=6)])
    assert [c['stim'] for c in cm] == ['vibration', 'thermal', 'thermal']
    vib, temp = band_signals(cm, 8)
    assert vib[100] > 0.9 and vib[50] == 0 and vib[300] == 0
    assert 3.5 < temp[590] < 4.0 + 1e-6 and temp[790] < temp[590] and temp[150] > 0
    cm = commands([dict(type='beat', start=0, end=2, bpm=120)])
    vib, _ = band_signals(cm, 2)
    assert vib[0] > 0.5 and vib[10] == 0 and vib[50] > 0.5 and vib[60] == 0, 'beat taps every 0.5 s at 120 bpm'
    sr = 8000  # click track at 150 bpm -> tempo found (or its half/double), strong beat; noise -> weak beat
    clicks = np.zeros(sr * 10, np.float32)
    for t in np.arange(0, 10, 0.4):
        clicks[int(t * sr):int(t * sr) + 200] = 0.8
    bpm, st, ph = tempo(clicks + 0.01 * np.random.default_rng(0).standard_normal(len(clicks)).astype(np.float32), sr)
    assert min(abs(bpm - x) for x in (75, 150, 300)) < 4 and st > BEAT_MIN, (bpm, st)
    clicks = np.roll(clicks, int(0.13 * sr))  # first click at 0.13 s -> phase 0.13 (or +k beats)
    ph = tempo(clicks, sr)[2]
    assert min(abs(ph - 0.13 - k * 0.4) for k in range(3)) < 0.02, ph
    assert tempo(np.random.default_rng(1).standard_normal(sr * 10).astype(np.float32), sr)[1] < BEAT_MIN
    print('engine OK')
