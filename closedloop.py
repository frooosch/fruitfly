"""Block-world survival game played through the whole-brain model.

Every 50 ms: the world (blocks, lava, chasing mobs) is rendered into the same 9x16 eye grid the movie lab uses,
brightness changes drive the ON/OFF visual neurons, the band (if on) drives touch and heat neurons, the brain runs
50 ms, and a TRAINED READ-OUT turns the activity of ~42k downstream neurons into moves (turn, dodge-jump).

What is learned and what is not (say this whenever the demo is shown):
  * The connectome and neuron model are fixed. Nothing in the brain learns.
  * The read-out is a linear decoder (ridge regression), trained by imitation: a scripted player shows good moves
    while the brain watches the game, then the decoder learns to predict those moves from brain activity
    (plus one DAgger round, where the decoder plays and the scripted player corrects). Like a brain-computer
    interface. It never reads the input neurons, only neurons downstream of them.
  * Walking pace is fixed; the fly only chooses where to turn and when to jump.
  * Band 'B': buzzes when a mob hits, warms with closeness to lava. Band 'A': off. Same decoder for both.
It shows that the simulated brain's activity carries enough about the game to steer by. Nothing about wanting,
fear or fun.

    .venv/bin/python closedloop.py      # trains + tests, writes static/world.json (~12 min on 4 fast cores)
"""
import base64
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
import experiment as X
from sim import DATA

OUT = Path(__file__).parent / 'static' / 'world.json'
SIZE, HEIGHT = 32, 4
GRASS, STONE, WOOD, LEAF, LAVA = 1, 2, 3, 4, 5
LUM = np.array([0, 0.34, 0.55, 0.28, 0.22, 0.85], np.float32)
MOB_LUM = 0.06
SECONDS, HEARTS = 40.0, 10
WALK, JUMP_SPEED, JUMP_FRAMES = 1.3, 5.0, 5       # blocks/s
MAX_TURN = 160.0                                   # deg/s
MOB_SPEED, MOB_EVERY, MOB_MAX, MOB_HALF = 1.15, 4.0, 5, 0.35
EYE_Y, RADIUS = 0.35, 0.2
SMOOTH = 3                                         # decoder input: spike counts over the last 3 frames (150 ms)
N_FEAT, RIDGE = 3000, 30.0


# ------------------------------------------------------------------ world
def make_world(seed=7):
    rng = np.random.default_rng(seed)
    w = np.zeros((SIZE, HEIGHT, SIZE), np.uint8)
    checker = np.add.outer(np.arange(SIZE), np.arange(SIZE)) % 2 == 0  # high-contrast floor: walking gives optic flow
    shade = (np.where(checker, 0.55, 1.45) * rng.uniform(0.9, 1.1, (SIZE, SIZE))).astype(np.float32)
    w[[0, -1], :2, :] = STONE
    w[:, :2, [0, -1]] = STONE
    for _ in range(12):
        x, z = rng.integers(3, SIZE - 3, 2)
        if abs(x - 8) + abs(z - 8) > 4:
            w[x, :rng.integers(1, HEIGHT), z] = STONE
    for _ in range(5):
        x, z = rng.integers(4, SIZE - 4, 2)
        if abs(x - 8) + abs(z - 8) > 5:
            w[x, :3, z] = WOOD
            w[x - 1:x + 2, 2:4, z - 1:z + 2] = LEAF
            w[x, 2, z] = WOOD
    lava = np.zeros((SIZE, SIZE), bool)
    lava[12:16, 12:17] = True
    lava[20:24, 6:9] = True
    w[np.broadcast_to(lava[:, None, :], w.shape)] = 0
    return w, shade, lava


def render_eye(world, shade, lava, x, z, heading, mobs=(), sub=3):
    """9x16 luminance grid. Columns: left eye on the left (azimuth +135..0 deg), right eye on the right (0..-135).
    Rows: elevation +60 (top) .. -60. Ray marching, sub x sub rays per patch; mobs are dark cubes."""
    gh, gw = E.GRID
    az = np.deg2rad(np.linspace(135, -135, gw * sub)) + heading
    el = np.deg2rad(np.linspace(60, -60, gh * sub))
    A, L = np.meshgrid(az, el)
    d = np.stack([np.cos(L) * np.cos(A), np.sin(L), np.cos(L) * np.sin(A)], -1).reshape(-1, 3)
    lum = np.full(len(d), np.nan, np.float32)
    dist = np.zeros(len(d), np.float32)
    mobs = np.asarray(mobs, np.float32).reshape(-1, 2)
    t, alive = 0.02, np.ones(len(d), bool)
    while t < 22 and alive.any():
        ids = np.flatnonzero(alive)
        p = np.array([x, EYE_Y, z]) + d[ids] * t
        ix, iy, iz = (np.floor(p[:, k]).astype(int) for k in range(3))
        out = (ix < 0) | (ix >= SIZE) | (iz < 0) | (iz >= SIZE) | (iy >= HEIGHT)
        ground = (iy < 0) & ~out
        ixc, izc, iyc = ix.clip(0, SIZE - 1), iz.clip(0, SIZE - 1), iy.clip(0, HEIGHT - 1)
        block = np.where(out | ground, 0, world[ixc, iyc, izc])
        v = LUM[block] * np.where(block == STONE, 0.8 + 0.4 * ((ix + iy + iz) % 2), 1.0)
        v = np.where(ground, np.where(lava[ixc, izc], LUM[LAVA], LUM[GRASS] * shade[ixc, izc]), v)
        v = np.where(out, 0.75 + 0.2 * d[ids, 1], v)
        hit = out | ground | (block > 0)
        if len(mobs):
            inmob = ((np.abs(p[:, None, 0] - mobs[None, :, 0]) < MOB_HALF) & (np.abs(p[:, None, 2] - mobs[None, :, 1]) < MOB_HALF)
                     & (p[:, None, 1] < 2 * MOB_HALF)).any(1)
            v = np.where(inmob, MOB_LUM, v)
            hit |= inmob
        lum[ids[hit]], dist[ids[hit]] = v[hit], t
        alive[ids[hit]] = False
        t += 0.04 + t * 0.02
    sky = np.isnan(lum)
    lum[sky] = 0.75 + 0.2 * d[sky, 1]
    fog = np.exp(-dist / 14)
    lum = lum * fog + 0.8 * (1 - fog) * (dist > 0)
    return lum.reshape(gh, sub, gw, sub).mean((1, 3))


def solid(world, x, z):
    ix, iz = int(np.floor(x)), int(np.floor(z))
    return not (0 <= ix < SIZE and 0 <= iz < SIZE) or world[ix, 0, iz] > 0


def move(world, x, z, dx, dz):
    """Slide along blocks. Returns new x, z and whether something was in the way."""
    blocked = False
    if not solid(world, x + dx + RADIUS * np.sign(dx), z):
        x += dx
    else:
        blocked = True
    if not solid(world, x, z + dz + RADIUS * np.sign(dz)):
        z += dz
    else:
        blocked = True
    return x, z, blocked


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ scripted player (teacher)
def teacher(world, lava_xz, x, z, h, mobs):
    """Good move for this state: steer away from mobs, lava and walls, jump when a mob is close.
    Returns (turn deg/s, jump 0/1). Only used to create training labels."""
    push = np.array([np.cos(h), np.sin(h)]) * 0.4
    for m in mobs:
        v = np.array([x, z]) - m
        d = np.hypot(*v)
        if d < 8:
            push += v / max(d, 0.3) ** 2 * 4
    v = np.array([x, z]) - lava_xz
    d = np.hypot(v[:, 0], v[:, 1])
    near = d < 3.5
    push += (v[near] / np.maximum(d[near], 0.3)[:, None] ** 2).sum(0) * 1.2
    for a in (-0.5, 0, 0.5):  # look ahead for walls
        for r in (0.8, 1.6):
            if solid(world, x + np.cos(h + a) * r, z + np.sin(h + a) * r):
                push += -np.array([np.cos(h + a), np.sin(h + a)]) * 1.5 / r
    want = np.arctan2(push[1], push[0])
    turn = float(np.clip(np.degrees(wrap(want - h)) * 3, -MAX_TURN, MAX_TURN))
    close = min((np.hypot(*(np.array([x, z]) - m)) for m in mobs), default=99)
    return turn, float(close < 1.6)


# ------------------------------------------------------------------ one game
def _readout_neurons(brain, driven):
    a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', usecols=['root_id', 'super_class'])
    a['idx'] = E._idx(a.root_id)
    a = a[a.super_class.isin(['central', 'visual_projection', 'descending']) & a.idx.notna()]
    idx = np.setdiff1d(a.idx.astype(int).to_numpy(), driven)
    return idx[brain.full2sim[idx] >= 0]


def play(cond, seed, decoder=None, noise=0.0, record_brain=False, model='stabilized'):
    """cond 'A' no band / 'B' band. decoder None -> the scripted player moves the fly (training data).
    Returns frames for the replay, plus decoder features and teacher labels for every frame."""
    world, shade, lava = make_world()
    lava_xz = np.argwhere(lava) + 0.5
    pops, brain = X._pops(), X._brain(model)
    order = ('visual_on', 'visual_off', 'touch', 'warm', 'cold')
    drv = np.concatenate([pops[k].idx.to_numpy() for k in order])
    sizes = [len(pops[k]) for k in order]
    ro = _readout_neurons(brain, drv)
    col = np.full(brain.N_all, -1, np.int64)
    col[ro] = np.arange(len(ro))
    r_on, c_on = E.retinotopy(pops['visual_on'])
    r_off, c_off = E.retinotopy(pops['visual_off'])
    g = E.GAIN
    st = brain.stream(drv, seed)
    rng = np.random.default_rng(seed + 100)
    x, z, h = 8.5, 8.5, np.deg2rad(35)
    mobs, mob_cd, next_mob = [], [], 1.0
    hearts, temp, vib_until, lava_cd, jump_left, jump_cd = HEARTS, 0.0, -1.0, 0.0, 0, 0.0
    eye = render_eye(world, shade, lava, x, z, h)
    n = int(SECONDS * E.FPS)
    counts = np.zeros((n, len(ro)), np.uint8)
    labels, frames, bm_i, bm_b = [], [], [], []
    for f in range(n):
        t = f / E.FPS
        # spawn mobs on a free cell far from the fly
        if t >= next_mob and len(mobs) < MOB_MAX:
            for _ in range(50):
                mx, mz = rng.integers(2, SIZE - 2, 2) + 0.5
                if not solid(world, mx, mz) and not lava[int(mx), int(mz)] and np.hypot(mx - x, mz - z) > 7:
                    mobs.append(np.array([mx, mz]))
                    mob_cd.append(0.0)
                    break
            next_mob = t + MOB_EVERY
        new = render_eye(world, shade, lava, x, z, h, mobs)
        d, eye = new - eye, new
        on = np.clip(d[r_on, c_on] / g['visual_contrast'], 0, 1) * g['visual_max_hz']
        off = np.clip(-d[r_off, c_off] / g['visual_contrast'], 0, 1) * g['visual_max_hz']
        dl = np.min(np.hypot(*(lava_xz - [x, z]).T))
        heat = (6.0 * np.exp(-max(dl - 0.5, 0) / 1.5)) if cond == 'B' else 0.0
        n_spk = 0
        for sub in range(5):
            ts = t + sub * E.BIN_MS / 1000
            vib = 1.0 if (cond == 'B' and ts < vib_until) else 0.0
            prev = temp
            temp += (E.BIN_MS / 1000 / 1.5) * (heat - temp)  # Peltier lag, as in engine.band_signals
            dT = (temp - prev) / (E.BIN_MS / 1000)
            warm = np.clip(g['thermo_phasic_hz_per_c_s'] * dT + g['thermo_tonic_hz_per_c'] * max(temp, 0), 0, g['max_hz'])
            cold = np.clip(-g['thermo_phasic_hz_per_c_s'] * dT, 0, g['max_hz'])
            rates = np.concatenate([on, off, np.full(sizes[2], min(vib * g['touch_max_hz'], g['max_hz'])),
                                    np.full(sizes[3], warm), np.full(sizes[4], cold)]).astype(np.float32)
            _, s_i = st.advance(rates, E.BIN_MS)
            n_spk += len(s_i)
            c = col[s_i]
            np.add.at(counts[f], c[c >= 0], 1)
            if record_brain:
                bm_i.append(s_i)
                bm_b.append(np.full(len(s_i), int(t / X.MAP_BIN_S), np.int32))
        # decide
        lab = teacher(world, lava_xz, x, z, h, mobs)
        labels.append(lab)
        if decoder is None:
            turn, jump = lab[0] + noise * rng.normal(), lab[1]
        else:
            feat = np.minimum(counts[max(0, f - SMOOTH + 1):f + 1, decoder['sel']].sum(0, dtype=np.float32), 255)
            y = (feat - decoder['mu']) / decoder['sd'] @ decoder['W'] + decoder['b']
            turn, jump = float(y[0]), float(y[1] > 0.5)
        turn = float(np.clip(turn, -MAX_TURN, MAX_TURN))
        jumped = False
        if jump and jump_cd <= t and jump_left == 0:
            jump_left, jump_cd, jumped = JUMP_FRAMES, t + 1.0, True
        h += np.deg2rad(turn) / E.FPS
        speed = JUMP_SPEED if jump_left else WALK
        jump_left = max(0, jump_left - 1)
        x, z, bumped = move(world, x, z, np.cos(h) * speed / E.FPS, np.sin(h) * speed / E.FPS)
        # mobs chase, hit, knock back
        hit = False
        for k, m in enumerate(mobs):
            v = np.array([x, z]) - m
            dist = np.hypot(*v)
            if dist > 0.6:
                step = v / dist * MOB_SPEED / E.FPS
                mobs[k][0], mobs[k][1], _ = move(world, m[0], m[1], *step)
            elif mob_cd[k] <= t:
                hearts -= 1
                hit = True
                mob_cd[k] = t + 1.0
                x, z, _ = move(world, x, z, *(v / max(dist, 1e-3) * 0.8))
        on_lava = lava[int(x), int(z)]
        burned = False
        if on_lava and lava_cd <= t:
            hearts -= 1
            burned = True
            lava_cd = t + 0.5
        if hit and cond == 'B':
            vib_until = t + 0.4
        frames.append(dict(x=round(x, 3), z=round(z, 3), h=round(float(h), 4), turn=round(turn, 1), jump=jumped,
                           hit=hit, burn=burned, hearts=hearts, temp=round(temp, 2), vib=bool(vib_until > t),
                           spikes=n_spk, mobs=[[round(float(m[0]), 2), round(float(m[1]), 2)] for m in mobs],
                           eye=base64.b64encode((eye * 255).clip(0, 255).astype(np.uint8).tobytes()).decode()))
        if hearts <= 0:
            break
    k = len(frames)
    sm = counts[:k].astype(np.uint16)
    for j in range(1, SMOOTH):
        sm[j:] += counts[:k - j]
    sm = np.minimum(sm, 255).astype(np.uint8)  # same as the decoder's on-line input
    out = dict(cond=cond, seed=seed, frames=frames, survived=round(k / E.FPS, 2), hearts=hearts,
               feats=sm, labels=np.array(labels, np.float32))
    if record_brain:
        si, sb = np.concatenate(bm_i), np.concatenate(bm_b)
        act, pos = np.unique(si, return_inverse=True)
        mapc = np.zeros((len(act), int(np.ceil(k / E.FPS / X.MAP_BIN_S))), np.uint16)
        np.add.at(mapc, (pos, np.minimum(sb, mapc.shape[1] - 1)), 1)
        out['brain_map'] = dict(bin_s=X.MAP_BIN_S, idx=base64.b64encode(act.astype('<u4').tobytes()).decode(),
                                counts=base64.b64encode(np.ascontiguousarray(mapc).astype('<u2').tobytes()).decode(),
                                n_bins=mapc.shape[1])
    return out


def _play(args):
    return play(*args[:2], **args[2])


# ------------------------------------------------------------------ training
def fit(games):
    """Ridge regression from smoothed spike counts of the most variable read-out neurons to the teacher's moves."""
    F = np.concatenate([g['feats'] for g in games])  # uint8, frames x ~42k
    Y = np.concatenate([g['labels'] for g in games])
    s1 = np.zeros(F.shape[1]); s2 = np.zeros(F.shape[1])
    for i in range(0, len(F), 500):  # variance in chunks (a float copy of F would need GBs)
        c = F[i:i + 500].astype(np.float32)
        s1 += c.sum(0); s2 += (c * c).sum(0)
    sel = np.argsort(s2 / len(F) - (s1 / len(F)) ** 2)[::-1][:N_FEAT]
    Xf = F[:, sel].astype(np.float32)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-3
    Z = (Xf - mu) / sd
    b = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + RIDGE * len(Z) * np.eye(len(sel)) / 100, Z.T @ (Y - b))
    pred = Z @ W + b
    r = np.corrcoef(pred[:, 0], Y[:, 0])[0, 1]
    return dict(sel=sel, mu=mu, sd=sd, W=W.astype(np.float32), b=b), float(r)


def main():
    t0 = time.time()
    lite = lambda g: {k: v for k, v in g.items() if k not in ('feats', 'labels')}
    with ProcessPoolExecutor(4) as ex:
        print('1/3 teacher plays while the brain watches', flush=True)
        games = list(ex.map(_play, [(c, s, dict(noise=40.0)) for c in 'AB' for s in (11, 12)]))
        dec, r = fit(games)
        print(f'   decoder fit r={r:.2f} ({time.time() - t0:.0f} s)', flush=True)
        print('2/3 decoder plays, teacher corrects (DAgger)', flush=True)
        games += list(ex.map(_play, [(c, s, dict(decoder=dec)) for c in 'AB' for s in (13, 14)]))
        dec, r = fit(games)
        print(f'   decoder fit r={r:.2f} ({time.time() - t0:.0f} s)', flush=True)
        print('3/3 test: same decoder, band off vs on, new seeds', flush=True)
        tests = list(ex.map(_play, [(c, s, dict(decoder=dec, record_brain=True)) for s in (21, 22) for c in 'AB']))
    world, shade, lava = make_world()
    blocks = [[int(x), int(y), int(z), int(world[x, y, z])] for x, y, z in np.argwhere(world > 0)]
    runs = {f"{g['cond']}{i // 2 + 1}": lite(g) for i, g in enumerate(tests)}
    OUT.write_text(json.dumps(dict(
        size=SIZE, height=HEIGHT, blocks=blocks, shade=np.round(shade, 2).tolist(), lava=np.argwhere(lava).tolist(),
        fps=E.FPS, seconds=SECONDS, hearts=HEARTS, grid=list(E.GRID), created=time.strftime('%Y-%m-%d %H:%M'),
        training=dict(games=len(games), frames=int(sum(len(g['labels']) for g in games)), turn_fit_r=round(r, 2),
                      features=N_FEAT, readout_pool=len(_readout_neurons(X._brain('stabilized'), np.concatenate(
                          [p.idx.to_numpy() for p in X._pops().values()])))),
        params=dict(walk=WALK, mob_speed=MOB_SPEED, max_turn=MAX_TURN), runs=runs), separators=(',', ':')))
    print(f'wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s')
    for k, g in runs.items():
        f = g['frames']
        print(k, 'survived', g['survived'], 's, hearts', g['hearts'], 'mob hits', sum(x['hit'] for x in f),
              'lava burns', sum(x['burn'] for x in f), 'jumps', sum(x['jump'] for x in f))


if __name__ == '__main__':
    # self-checks: the eye sees sky above ground, turning changes the view, a mob in front darkens the view
    w, s, lv = make_world()
    e0 = render_eye(w, s, lv, 8.5, 8.5, 0.0)
    assert e0.shape == E.GRID and e0[0].mean() > e0[-1].mean()
    assert np.abs(render_eye(w, s, lv, 8.5, 8.5, 1.0) - e0).mean() > 0.01
    assert render_eye(w, s, lv, 8.5, 8.5, 0.0, [[9.6, 8.5]]).mean() < e0.mean() - 0.02
    assert solid(w, 0.5, 5) and not solid(w, 8.5, 8.5) and not lv[8, 8]
    tt, _ = teacher(w, np.argwhere(lv) + 0.5, 8.5, 8.5, 0.0, [np.array([10.0, 8.0])])
    assert tt > 0, 'mob ahead-right -> turn left'
    print('self-checks OK', flush=True)
    main()
