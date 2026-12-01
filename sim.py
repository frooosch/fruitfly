"""Whole-brain leaky integrate-and-fire model of Drosophila (FlyWire v783).

NumPy port of Shiu et al. 2024 (Nature, doi:10.1038/s41586-024-07763-9; github.com/philshiu/Drosophila_brain_model, MIT).
Same equations and constants as their model.py:
    dv/dt = (v0 - v + g - a) / t_mbr      dg/dt = -g / tau       (frozen while refractory)
    spike when v > v_th -> v = v_rst, g = 0; refractory 2.2 ms; synaptic delay 1.8 ms
    each presynaptic spike adds w_syn * sign * synapse_count to g of the target
    driven neurons get Poisson kicks of w_syn * 250 on v and have no refractory period

Two variants (MODELS):
  'shiu2024'   the published model: signs from predicted transmitter (GABA/Glu inhibitory, everything else
               excitatory), no adaptation (a = 0).
  'stabilized' (default) the published model plus two changes, made because the published model goes into
               self-sustaining whole-brain activity when thermosensory neurons are driven (see README):
               1. signs: a literature-verified transmitter (FlyWire `known_nt`) overrides the prediction, and
                  dopamine / serotonin / octopamine have no fast synaptic effect (they act through slow receptors);
               2. spike-frequency adaptation a: +0.5 mV per spike, decaying with tau 300 ms.
Other differences from Brian2: forward Euler at dt = 0.1 ms, and time-varying Poisson rates. Neurons that cannot
be reached from any driven neuron are dropped; with no input they stay at rest forever, so this changes nothing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / 'data'
P = dict(v0=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8, w_syn=0.275, f_poi=250, dt=0.1,
         a_inc=0.0, tau_a=300.0)
MODELS = {
    'shiu2024': dict(signs='shiu', params=P),
    'stabilized': dict(signs='known', params=dict(P, a_inc=0.5)),
}


def load_connectome(signs='shiu'):
    """Flywire ids (Shiu index order) and edges (pre, post, signed synapse count), cached per sign rule."""
    cache = DATA / f'connectome_783_{signs}.npz'
    if not cache.exists():
        ids = pd.read_csv(DATA / 'Completeness_783.csv', index_col=0).index.to_numpy(np.int64)
        c = pd.read_parquet(DATA / 'Connectivity_783.parquet',
                            columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
        pre, post = c.iloc[:, 0].to_numpy(np.int32), c.iloc[:, 1].to_numpy(np.int32)
        w = c.iloc[:, 2].to_numpy(np.float32)
        if signs == 'known':
            a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', usecols=['root_id', 'top_nt', 'known_nt'],
                            low_memory=False).drop_duplicates('root_id').set_index('root_id').reindex(ids)
            known = a.known_nt.astype(str).str.split(r'[;,]').str[0].str.strip()
            s = np.where(a.top_nt.isin(['gaba', 'glutamate']), -1.0,
                         np.where(a.top_nt.isin(['dopamine', 'serotonin', 'octopamine']), 0.0, 1.0))
            s = np.where(known == 'acetylcholine', 1.0, np.where(known.isin(['gaba', 'glutamate', 'histamine']), -1.0, s))
            w = (np.abs(w) * s[pre]).astype(np.float32)
        np.savez(cache, ids=ids, pre=pre, post=post, w=w)
    z = np.load(cache)
    return z['ids'], z['pre'], z['post'], z['w']


def reachable(n, pre, post, seeds):
    """All neurons downstream of `seeds` (any path length), including the seeds."""
    seen = np.zeros(n, bool)
    seen[seeds] = True
    frontier = seen.copy()
    while frontier.any():
        nxt = np.zeros(n, bool)
        nxt[post[frontier[pre]]] = True
        frontier = nxt & ~seen
        seen |= nxt
    return np.flatnonzero(seen)


class Brain:
    def __init__(self, input_neurons, model='stabilized'):
        """input_neurons: indices (Shiu order) of every neuron that may ever receive Poisson drive."""
        self.model = model
        self.p = MODELS[model]['params']
        self.ids, pre, post, w = load_connectome(MODELS[model]['signs'])
        self.N_all = len(self.ids)
        self.keep = reachable(self.N_all, pre, post, np.unique(input_neurons))  # sim index -> full index
        self.full2sim = np.full(self.N_all, -1, np.int64)
        self.full2sim[self.keep] = np.arange(len(self.keep))
        m = self.full2sim[pre] >= 0  # downstream-closed set: if pre is kept, post is kept too
        pre, post, w = self.full2sim[pre[m]], self.full2sim[post[m]], w[m]
        self.N = N = len(self.keep)
        order = np.argsort(pre, kind='stable')
        self.indptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=N))))
        self.col = post[order].astype(np.int32)
        self.w = (w[order] * self.p['w_syn']).astype(np.float32)

    def run(self, channels, duration_ms, bin_ms=10.0, seed=0, progress=None):
        """channels: list of (full_indices[k], rates_hz[n_bins, k]). Rate bin b covers [b*bin_ms, (b+1)*bin_ms).

        Returns spike step indices and full-brain neuron indices (int32 arrays).
        """
        drv = np.concatenate([np.asarray(i) for i, _ in channels])
        rates = np.concatenate([np.asarray(r, np.float32) for _, r in channels], axis=1)  # [n_bins, n_driven]
        st = self.stream(drv, seed)
        n_bins = int(round(duration_ms / bin_ms))
        out_t, out_i = [], []
        for b in range(n_bins):
            t, i = st.advance(rates[b] if b < len(rates) else np.zeros(rates.shape[1], np.float32), bin_ms)
            out_t.append(t)
            out_i.append(i)
            if progress and b % 20 == 0:
                progress(b / n_bins)
        return np.concatenate(out_t), np.concatenate(out_i)

    def stream(self, driven, seed=0):
        """Stateful simulation that can be advanced chunk by chunk (closed loop: the next input may depend on
        the last output). driven: full indices that receive Poisson drive, in the order of the rate vectors."""
        return Stream(self, driven, seed)


class Stream:
    def __init__(self, brain, driven, seed):
        self.b, p = brain, brain.p
        self.drv = brain.full2sim[np.asarray(driven)]
        assert (self.drv >= 0).all(), 'driven neuron missing from simulation'
        N, dt = brain.N, p['dt']
        self.dly, self.rfc = int(round(p['t_dly'] / dt)), int(round(p['t_rfc'] / dt))
        self.no_rfc = np.zeros(N, bool)
        self.no_rfc[self.drv] = True
        self.rng = np.random.default_rng(seed)
        self.v = np.full(N, p['v0'], np.float32)
        self.g = np.zeros(N, np.float32)
        self.ad = np.zeros(N, np.float32)  # adaptation (mV)
        self.refr = np.zeros(N, np.int16)
        self.ring = np.zeros((self.dly + 1, N), np.float32)
        self.s = 0  # global step counter

    def advance(self, rates, ms):
        """Run `ms` milliseconds with constant Poisson rates (Hz, one per driven neuron).
        Returns spike step indices (global) and full-brain neuron indices."""
        b, p = self.b, self.b.p
        dt = p['dt']
        dv, dg = dt / p['t_mbr'], np.float32(np.exp(-dt / p['tau']))
        da = np.float32(np.exp(-dt / p['tau_a']))
        kick = p['w_syn'] * p['f_poi']
        prob = np.asarray(rates, np.float32) * (dt * 1e-3)
        v, g, ad, refr, ring, drv = self.v, self.g, self.ad, self.refr, self.ring, self.drv
        out_t, out_i = [], []
        for _ in range(int(round(ms / dt))):
            s = self.s
            slot = ring[s % (self.dly + 1)]
            g += slot
            slot[:] = 0
            live = refr <= 0
            refr[~live] -= 1
            v = np.where(live, v + (p['v0'] - v + g - ad) * dv, v)
            g = np.where(live, g * dg, g)
            if p['a_inc']:
                ad *= da
            hit = drv[self.rng.random(len(drv), dtype=np.float32) < prob]
            v[hit] += kick
            spk = np.flatnonzero(live & (v > p['v_th']))
            if len(spk):
                v[spk] = p['v0']
                g[spk] = 0
                refr[spk[~self.no_rfc[spk]]] = self.rfc
                ad[spk] += p['a_inc']
                starts, ends = b.indptr[spk], b.indptr[spk + 1]
                lens = ends - starts
                k = np.repeat(starts - np.cumsum(lens) + lens, lens) + np.arange(lens.sum())
                ring[(s + self.dly) % (self.dly + 1)] += np.bincount(b.col[k], weights=b.w[k], minlength=b.N).astype(np.float32)
                out_t.append(np.full(len(spk), s, np.int32))
                out_i.append(b.keep[spk].astype(np.int32))
            self.s += 1
        self.v, self.g = v, g
        if not out_t:
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        return np.concatenate(out_t), np.concatenate(out_i)


def index_of(flywire_ids):
    ids = load_connectome()[0]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    return pos.reindex(flywire_ids).dropna().astype(int).to_numpy()


SHIU_SUGAR = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345, 720575940617000768,
              720575940630797113, 720575940632889389, 720575940621754367, 720575940621502051, 720575940640649691,
              720575940639332736, 720575940616885538, 720575940639198653, 720575940620900446, 720575940617937543,
              720575940632425919, 720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
              720575940611875570]
MN9 = 720575940660219265


def validate():
    """1) Shiu et al. 2024 / example.ipynb: their 21 sugar GRNs (20 survive in v783) at 100 Hz drive the proboscis
    motor neuron MN9, with only a few hundred neurons active. Must hold for both variants.
    2) No drive, no activity.  3) Stabilized variant: activity stops after thermosensory drive ends."""
    import time
    sugar, mn9 = index_of(SHIU_SUGAR), index_of([MN9])[0]
    a = pd.read_csv(DATA / 'annotations.tsv', sep='\t', usecols=['root_id', 'cell_type'])
    hot = index_of(a[a.cell_type == 'TRN_VP2'].root_id)
    report = {}
    for model in MODELS:
        brain = Brain(np.r_[sugar, hot], model)
        t0 = time.time()
        st, si = brain.run([(sugar, np.full((1, len(sugar)), 100.0))], duration_ms=1000, bin_ms=1000, seed=1)
        n_active, mn9_hz = len(np.unique(si)), int((si == mn9).sum())
        r = np.zeros((200, len(hot)), np.float32)
        r[:100] = 40
        st2, si2 = brain.run([(hot, r)], duration_ms=2000, bin_ms=10, seed=1)
        persist = int((st2 * brain.p['dt'] > 1200).sum())
        report[model] = dict(mn9_hz=mn9_hz, active=n_active, thermo_active=len(np.unique(si2)),
                             spikes_after_thermo_offset=persist, wall_s=round(time.time() - t0, 1))
        print(model, report[model], flush=True)
        assert mn9_hz > 20, 'MN9 should be strongly activated by sugar GRN drive'
        assert 150 < n_active < 1000, 'Shiu et al. report roughly 400 active neurons for this stimulus'
        st0, _ = brain.run([(sugar, np.zeros((1, len(sugar))))], duration_ms=200, bin_ms=200)
        assert len(st0) == 0, 'no drive must mean no activity'
    assert report['stabilized']['spikes_after_thermo_offset'] == 0, 'stabilized model must not self-sustain'
    return report


if __name__ == '__main__':
    import json
    rep = validate()
    (DATA.parent / 'validation.json').write_text(json.dumps(rep, indent=1))
    print('validation OK')
