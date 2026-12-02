# SYNQ Neural Lab

A computational proof of concept for SYNQ. Upload any movie clip and the system:

1. analyses it into time-aligned features (or paste a YouTube/Vimeo/direct video link instead of uploading),
2. turns story cues into wristband commands (vibration and thermal),
3. converts both the movie and the band output into input for real, annotated sensory neurons of the fruit fly,
4. simulates the **whole FlyWire brain** (138,639 neurons, 15.1M connections) under 5 conditions,
5. shows the spikes and the comparisons in a local web dashboard.

The dashboard opens on a 3D stage: a procedurally modelled fly wearing the band watches the movie on a screen, and a
3D cloud of all 139k neurons (real soma positions) lights up with the simulated spikes. The fly and band are
illustrations; the brain cloud and every number come from the simulation. The 3D view loads three.js from jsDelivr.

Every neural number on the dashboard comes from the simulation. Nothing is random filler.

## Run it

```bash
cd synq-neural-lab
.venv/bin/python server.py          # http://127.0.0.1:8765
```

First-time setup if the `.venv` or `data/` folder is missing:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pandas pyarrow imageio-ffmpeg yt-dlp
curl -L --create-dirs -o data/Connectivity_783.parquet https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Connectivity_783.parquet
curl -L --create-dirs -o data/Completeness_783.csv https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/main/Completeness_783.csv
curl -L --create-dirs -o data/annotations.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
```

Self-checks (each fails loudly if the logic breaks):

```bash
.venv/bin/python sim.py          # model validation against Shiu et al. 2024 -> validation.json
.venv/bin/python engine.py       # translation engine
.venv/bin/python experiment.py   # end-to-end run on samples/synthetic_test_scene.mp4
```

Performance on an Apple M4 laptop: about 3.5 s of CPU per simulated second for the whole brain. The default run
(20 s window × 5 conditions × 2 seeds) takes about 3–4 minutes on 8 cores. The window can be up to 60 s and 5 seeds.

## Block-world game (closed loop)

`closedloop.py` lets the simulated brain play a small survival game of our own: mobs chase the fly, lava burns.
Every 50 ms the game is rendered into the fly's 9x16 eye grid, the brain runs 50 ms, and a trained read-out turns
the activity of neurons downstream of the eyes and band into moves (steer, dodge-jump). The brain itself does not
learn: the read-out is a ridge-regression decoder trained by imitation of a scripted player (plus one DAgger round),
like a brain-computer interface. The same decoder then plays with the band off and on; section 4 of the dashboard
replays the games from `static/world.json`.

    .venv/bin/python closedloop.py      # trains + tests, ~11 min on 4 fast cores

## Music

Songs can be uploaded too (mp3, wav, m4a, flac, ogg). The fly hears the track and watches a waveform visualizer made
from it; the band gets a **Music beat** cue that taps 60 ms on every beat. Tempo and beat phase come from the
autocorrelation of a 10 ms onset envelope (`engine.tempo`), so the taps land on the drums. For a beat cue, the
brain's response is measured at the start of every bar, plus any hits you mark. Out of sync then means the same
taps between the drums.

Demo track: `samples/make_thrash.py` writes an original 20 s thrash-metal track at 212 BPM, the tempo of
"Master of Puppets". Only the tempo and style are borrowed. The riff, drums and sound are synthesised, so it can be
published. To try the real song, upload your own copy in the local lab; do not export that run to the public demo.

Under every chart the dashboard writes a **Result** (numbers read from the run) and **What it means** (a reading
chosen from those numbers), for movies and music alike.

## Online demo (Vercel)

Vercel and similar hosts can only serve static files, so they cannot run the simulation. `public/` holds a read-only
copy of the dashboard with precomputed runs; `vercel.json` points Vercel at it. Upload and Run are hidden there.
To refresh it after new runs:

```bash
.venv/bin/python export_static.py                 # the synthetic sample run
.venv/bin/python export_static.py <job_id> ...    # chosen runs (only publish videos you have the rights to)
```

Then commit `public/` and push. Vercel redeploys on its own.

Demo clips: a synthetic test scene (made for this project), "WTF Boom", and a 22 s excerpt from *Sintel*
(© copyright Blender Foundation | durian.blender.org, licensed CC BY 3.0; excerpt re-encoded, no other changes).

## 1. Research summary: which models are usable

| Resource | What it is | Use here |
|---|---|---|
| **Shiu et al. 2024** (Nature), `philshiu/Drosophila_brain_model`, MIT | Leaky integrate-and-fire model of the **entire** FlyWire brain. Brian2, Poisson activation of chosen neurons. Validated on taste and grooming circuits | **Core model.** Ported line by line to NumPy (`sim.py`) so input rates can change over time and no C++ toolchain is needed. Brian2 + joblib would also work, but time-varying input needs TimedArray and it is slower to iterate on. |
| **FlyWire connectome v783** (Dorkenwald et al. 2024) | Synapse-level wiring of one adult female brain | Wiring, through Shiu's `Connectivity_783.parquet` (synapse counts, sign). |
| **FlyWire annotations** (Schlegel et al. 2024), `flyconnectome/flywire_annotations` | Cell class, type, side, soma positions, predicted and known transmitters | Picks the sensory entry points, analysis groups and brain map, and gives the literature-known transmitters used by the stabilized variant. |
| **FlyWire Codex** | Web browser for the same data | Useful for exploring circuits by hand. Bulk download needs a login, so the GitHub release above is used instead. |
| **Fly Hero** (`bsgelman/fly-hero`, MIT) | Shiu-style LIF network on a 6,900-neuron subgraph of the male CNS connectome, learning a rhythm game with dopamine plasticity | Confirms a NumPy port of Shiu's equations is practical. Not reused: different connectome (male CNS), a hand-picked subgraph and a 1 ms step. Its finding that shuffled wiring "fires out of control" matches the instability we found (below). |
| Lappalainen et al. 2024 (connectome-constrained visual system) | Trained model of the optic lobe motion pathway | Not used. It is optic-lobe only and needs PyTorch training. A future upgrade path for realistic visual input. |

Why not other approaches: rate models lose spike timing, which is the synchrony question. Detailed compartmental
models have no parameters at this scale.

## 2. Circuits (all real FlyWire cell types)

| Channel | Cells | n | Rationale |
|---|---|---|---|
| Movie: visual ON | Mi1, Tm3 | 3,340 | Main ON-pathway columnar inputs to T4 (Behnia et al. 2014) |
| Movie: visual OFF | Tm1, Tm2 | 3,106 | OFF-pathway inputs to T5 |
| Movie: sound | Johnston's organ auditory (JO-A/B) | 387 | Fly hearing organ, sensitive to about 100–1000 Hz |
| SYNQ vibration | head bristle mechanoreceptors (BM_*), left side, without taste bristles | 115 | Touch receptors. One side only, standing in for one wrist |
| SYNQ warmth | arista hot cells TRN_VP2 | 7 | Gallio et al. 2011 |
| SYNQ cold | arista cold cells TRN_VP3a/b | 9 | Gallio et al. 2011 |

Photoreceptors (R1–8) and lamina cells are deliberately **not** used as inputs. Their transmitter (histamine) is not
in FlyWire's predicted classes, so their signs in the model are unreliable, and their graded sign-inverting
signalling cannot be captured by an LIF neuron. Driving the medulla ON/OFF columns sidesteps both problems.

## 3. Architecture

```
video upload ──ffmpeg──▶ features (50 ms): luminance per 9×16 patch, motion, colour warmth,
                         audio envelope 100–1000 Hz, low band, onsets            engine.extract_features
           ──heuristics + user edits──▶ events (explosion, impact, fire, cold, heartbeat, suspense, calm, touch)
           ──templates──▶ wristband commands {t, event, stim, pattern, intensity, freq_hz, duration, target_c}
           ──actuator model──▶ vibration amplitude + skin temperature (Peltier lag) at 10 ms
           ──input mapping──▶ Poisson rates per neuron (10 ms)                     engine.neural_channels
           ──whole-brain LIF──▶ spikes (0.1 ms)                                     sim.Brain.run
           ──analysis──▶ group rates, raster, brain map, metrics                     experiment.analyse
server.py (Python stdlib HTTP, uploads, jobs, results)  ◀──▶  static/ (vanilla JS + canvas dashboard)
```

Stack: Python 3.12, NumPy and pandas, ffmpeg (bundled with imageio-ffmpeg), and a stdlib HTTP server. The front end
is plain HTML, CSS and JS with no build step. Results are saved as JSON in `data/results/` with every parameter, so any
run can be reloaded and exported.

## 4. Conditions and metrics

| | Condition | Stimulation |
|---|---|---|
| A | Control | movie only |
| B | SYNQ synchronized | movie + band at the annotated times |
| C | SYNQ unsynchronized | movie + the **same** band drive circularly shifted (random 25–75 % of the window, or user-set). Total input is identical |
| D | SYNQ excessive | movie + band × gain (2.5) + constant background vibration |
| S | SYNQ alone | band without movie. This is the control needed to test additivity |

Identical initial conditions: every channel is always present (rate 0 when off), so for a given seed the movie's
Poisson input is drawn identically in every condition. A difference between conditions is caused by SYNQ.

Metrics: firing rate per group (inputs, 2nd-order targets of each channel, "integrators" that sit at most 2 synapses
from both movie and SYNQ inputs, central/descending/motor classes); evoked response at SYNQ cues and at movie events;
latency of the SYNQ effect (B vs A); **synchrony effect** (B − C at movie events); **multisensory integration index**
(B − (A+S)) / (A+S); **saturation** (output gain per input spike, B vs D); **adaptation** (response to successive
vibration cues); and neurons modulated by more than 1 Hz. All are shown as mean ± SD across seeds.

## 5. An important finding about the published model

Driving just the 7 hot cells (TRN_VP2) at 40 Hz in the published Shiu et al. 2024 model recruits about 10,000
neurons. Activity then **sustains itself** after the stimulus stops: about 700k spikes in the 0.8 s after offset. The
loop runs through antennal-lobe local neurons and Kenyon cells. In the model these count as excitatory because their
*predicted* transmitter is serotonin, dopamine or acetylcholine. Shiu et al. only ran 1 s trials of taste and
grooming stimuli, where this does not show up.

`stabilized` (the default) makes two documented changes. (1) A literature-verified transmitter (`known_nt`)
overrides the prediction, and dopamine, serotonin and octopamine have no fast synaptic effect. (2) Mild spike-frequency
adaptation is added (+0.5 mV per spike, τ = 300 ms). Result: the sugar→MN9 validation still holds (38 Hz, 351 active
neurons vs Shiu's ~400), and activity stops when thermal input stops. The original model can still be selected in
the dashboard so the difference can be shown. Short-term synaptic depression was also tested; it stopped the runaway
too, but it abolished the MN9 response, so it was rejected.

## 6. Scientifically grounded vs engineering approximations

**Grounded:** connectome wiring; Shiu neuron model and constants; validation against a published result; identity of
the entry cell types; thermosensors coding temperature *change*; identical-input experimental design; statistics
across seeds.

**Approximations (all constants in `engine.GAIN`, saved with each result):** pixel/audio → Poisson rate mappings;
coarse retinotopy; wrist mapped to head bristles; actuator frequency not modelled; Peltier as a first-order lag;
heuristic event detection; LIF neurons (no graded potentials, no neuromodulation, no plasticity); the stabilized
variant's sign rule and adaptation.

**Not claimed:** nothing here measures human immersion, emotion, enjoyment or addiction. A fly does not follow
narrative. More spikes does not mean a better experience. Results show how *modelled fly circuits* respond to
movie-derived and band-derived inputs.

## 7. MVP status and next steps

Done: upload and analysis of any video, editable story cues, command generation, 5-condition whole-brain
experiment, metrics, dashboard and export.

Next: (1) semantic event detection with a vision-language model (scene description → event type), kept separate from the
heuristics so the two can be compared; (2) Human Cues: let a second user trigger `touch` events live; (3) a
dose-response sweep (intensity × synchrony offset) as a batch job; (4) more seeds and statistical tests (paired
across seeds); (5) a trained connectome-constrained visual front end (Lappalainen et al. 2024) to replace the
luminance-change mapping; (6) a Brian2 cross-check of the NumPy port on identical inputs.
