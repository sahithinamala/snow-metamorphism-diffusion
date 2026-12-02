# Snow metamorphism: from 3D X-ray data to conditional diffusion

A learning project, built from scratch: **predict how the 3D microstructure of snow changes over time**, using
real X-ray tomography time series. It goes step by step, from opening the data, to a simple neural-network
baseline, to a diffusion model, to a diffusion model conditioned on temperature, and finally to a research test
on conditions the model has never seen.

Every script is commented to explain the concepts it uses, and this README records not only *what* was done
but *why*, what went wrong, and what was learned.

**Contents**
1. [Background: what is snow metamorphism?](#1-background-what-is-snow-metamorphism)
2. [The dataset](#2-the-dataset)
3. [Setup, hardware, git](#3-setup-hardware-git)
4. [Repository layout](#4-repository-layout)
5. [Glossary of concepts](#5-glossary-of-concepts)
6. [Roadmap and status](#6-roadmap-and-status)
7. [Stage 1: Understand the dataset](#7-stage-1-understand-the-dataset)
8. [Stage 2: Simple prediction baseline](#8-stage-2-simple-prediction-baseline)
9. [Stage 3: Diffusion model](#9-stage-3-diffusion-model-unconditional)
10. [Stage 4: Environmental conditioning](#10-stage-4-environmental-conditioning)
11. [Stage 5: Research experiments](#11-stage-5-research-experiments)
12. [Problems met and decisions taken](#12-problems-met-and-decisions-taken)
13. [Run times and resources](#13-run-times-and-resources)
14. [Open questions and next steps](#14-open-questions-and-next-steps)
15. [References](#15-references)

---

## 1. Background: what is snow metamorphism?

Snow on the ground is a porous 3D mesh of ice grains and air (typically 70–95% air). It is never at rest:
- **Water vapour** constantly leaves some ice surfaces (sublimation) and freezes onto others (deposition).
- **Without a temperature gradient** (isothermal), curvature drives this:
  - Sharp tips and thin branches have a slightly higher vapour pressure, so they shrink.
  - Flatter and concave parts grow.
  - Result: **grains round off and coarsen.**
- **With a temperature gradient** (warmer below, colder above, as in a real snowpack):
  - Vapour flows from warm to cold, giving faceted crystals and eventually **depth hoar**, large cup-shaped crystals.
  - Depth hoar layers are weak, and a major cause of avalanches.
- The snow also **settles** (compacts) under its own weight.

These changes control the snow's mechanical strength, how it reflects sunlight, and how heat and air move
through it, so predicting them matters for avalanche forecasting, climate models and remote sensing.

The single most important number describing this evolution is the **specific surface area (SSA)**: ice surface
area per kg of ice. Thin needles have a lot of surface (high SSA); round grains have little (low SSA).
Metamorphism almost always makes SSA go down over time.

---

## 2. The dataset

### 2.1 Source
- **Dataset:** Dick, Calonne, Hagenmuller & Laurent (2026). *Time series and videos of 3D snow images: 20
  scenarios of dry snow metamorphism monitored by X-ray tomography.* PANGAEA,
  https://doi.org/10.1594/PANGAEA.992556
- **Paper:** *Monitoring dry snow metamorphism using 4D tomography across 20 experimental conditions*, Earth
  Syst. Sci. Data, https://doi.org/10.5194/essd-2026-36
- **Downloaded to:** `/home/ubuntu/us-west-3-fs/sahithi/_exp/data/`
  - `<name>_seg/<name>_seg.zarr/array/` per experiment (unzipped).
  - `Videos/` holds 20 mp4s plus `Readme.txt`.
  - About 140 GB when complete.

### 2.2 What was measured
- A small snow sample (~1 cm) sits in a cold room for **7 days**.
- An X-ray CT scanner takes a 3D image of it **every 4 hours**, at **8.5 µm** resolution.
- Each 3D image was **segmented** by the authors, so every voxel is labelled **0 = air** or **1 = ice**.
- **20 experiments** vary the conditions:

| experiment | snow type | density | gradient (K/m) | mean temp (°C) | used for |
|---|---|---|---|---|---|
| DF_light_grad_10_3 | DF | light | 10 | −3 | train |
| DF_light_grad_40_3 | DF | light | 40 | −3 | train |
| DF_light_grad_100_3 | DF | light | 100 | −3 | train (41 scans, see §2.6) |
| DF_light_iso_3 | DF | light | 0 | −3 | train |
| DF_light_iso_8 | DF | light | 0 | −8 | **held out** |
| DH_light_iso_3 | DH | light | 0 | −3 | train |
| FC_light_iso_3 | FC | light | 0 | −3 | train |
| RG_dense_grad_10_3 | RG | dense | 10 | −3 | train |
| RG_dense_grad_40_3 | RG | dense | 40 | −3 | train |
| RG_dense_grad_100_3 | RG | dense | 100 | −3 | train |
| RG_light_grad_10_3 | RG | light | 10 | −3 | train |
| RG_light_grad_10_8 | RG | light | 10 | −8 | **held out** |
| RG_light_grad_10_17 | RG | light | 10 | −17 | train |
| RG_light_grad_40_3 | RG | light | 40 | −3 | train |
| RG_light_grad_40_8 | RG | light | 40 | −8 | **held out** (scans 148–164 h missing) |
| RG_light_grad_40_17 | RG | light | 40 | −17 | train |
| RG_light_grad_100_3 | RG | light | 100 | −3 | train |
| RG_light_grad_100_8 | RG | light | 100 | −8 | **held out** |
| RG_light_grad_100_17 | RG | light | 100 | −17 | train |
| RG_light_iso_3 | RG | light | 0 | −3 | train (scan at 104 h missing) |

**Snow types** follow the international snow classification:
- **DF**: decomposing and fragmented precipitation particles (broken-up fresh snow)
- **RG**: rounded grains
- **FC**: faceted crystals
- **DH**: depth hoar

**How to read a name:** `RG_light_grad_40_8` means rounded grains, light density, temperature gradient
40 K/m, mean temperature −8 °C. `iso` means no gradient (0 K/m).

### 2.3 One experiment = one 4D array
```
a.shape = (t, z, y, x) = (42, 900, 1300, 1300),  dtype uint8,  values 0 (air) / 1 (ice)
```
| axis | meaning | size | physical size |
|---|---|---|---|
| **t** | scan number (time); scan t was taken at t × 4 h | 42 (0 … 164 h) | 7 days |
| **z** | height in the sample; **z = 0 is the bottom** (found in Stage 1 from the settling) | 900 | 7.65 mm |
| **y, x** | horizontal position | 1300 each | 11.05 mm each |

- **One scan** is 900 × 1300 × 1300 = 1.5 billion voxels = **1.5 GB** in memory.
- **The whole experiment** is **64 GB** in memory, but only about 4.8 GB on disk, because it's compressed.
- **Constants:**
  - `VOXEL_UM = 8.5` and `HOURS_PER_SCAN = 4` come from the PANGAEA abstract, not from the files (whose
    attributes are empty).
  - Cross-check: 41 intervals × 4 h = 164 h ≈ 7 days.
  - `ICE_DENSITY = 917 kg/m³` is a physical constant.

### 2.4 How it is stored on disk: zarr
```
DF_light_grad_10_3_seg.zarr/array/
 ├── .zarray      text file: shape [42,900,1300,1300], chunks [3,113,163,163], dtype uint8, compressor blosc/lz4
 ├── 0.0.0.0      one compressed block (~0.6–0.8 MB)
 ├── 0.0.0.1
 ├── ...
 └── 13.7.7.7     7,168 block files in total
```
- **The array is cut into blocks** of 3 scans × 113 heights × 163 rows × 163 columns. Each block is one file.
- **The file name is the block's address**, `t.z.y.x`, as block indices. For example, `0.3.4.4` is scans 0–2,
  heights 339–451, rows 652–814 and columns 652–814: a ~1 × 1.4 × 1.4 mm piece of snow at 0, 4 and 8 h.
- **Block counts:** 42/3 = 14 time-blocks, and 8 blocks along each of z, y and x, so 14 × 8 × 8 × 8 = 7,168.
- **Compression works very well:** one block is 9 MB raw and 0.6 MB compressed, because snow is mostly air
  (long runs of 0).
- **Reading only touches the blocks it needs.** When you slice `a[...]`, zarr finds the blocks that overlap,
  decompresses only those, and stitches them together.
- **Verified:** decoding `0.3.4.4` by hand gives exactly `a[0:3, 339:452, 652:815, 652:815]`.

```python
from snowlib.dataset import open_experiment
a = open_experiment("DF_light_grad_10_3")     # lazy: reads only .zarray
a[10, 450]                                    # one horizontal slice at 40 h, 1300×1300   (~0.2 s)
a[10, 400:464, 600:664, 600:664]              # one 64³ cube                              (~0.04 s)
a[10]                                         # one full scan, 1.5 GB                     (~7 s)
# never a[:]  -> 64 GB
```
Small cubes are fastest because they touch few blocks. That's one reason all models train on 64³ cubes.

### 2.5 Downloading (`stage1_explore/00_download.py`)
- **PANGAEA stores large files on tape.** The first request returns **HTTP 503 "loading from tape"**. After
  roughly 1–5 minutes the file is staged and the download starts. The script retries every 30 s.
- **Request only about 2 files at a time.** Six parallel requests got refused.
- Each zip is downloaded, unzipped into `<name>_seg/` and then deleted.

### 2.6 Data quirks found
- **The top z layer (z = 899) is empty** in 37 of 42 scans of DF_light_grad_10_3, an edge artefact. All
  cube cutting stops at z ≤ 898.
- **`DF_light_grad_100_3` has 41 scans, not 42**, and the authors' Readme doesn't mention it.
  - No step shows the doubled change that a missing *middle* scan would produce.
  - So most likely the last scan (164 h) is missing, and t × 4 h stays correct. *Likely, not confirmed.*
- **Missing scans listed by the authors:** `RG_light_iso_3` has no scan at 104 h, and `RG_light_grad_40_8`
  has none from 148 to 164 h.
  - **What `RG_light_iso_3` actually contains:** the 104 h scan is *not removed* (the array still has 42 scans,
    so t × 4 h stays correct). It's a **broken placeholder**: its mid-height ice fraction is 0.098, against
    0.246 for every other scan.
  - **Bug this exposed:** the pair builder's first check only rejected scans with under 20% of the usual ice, so
    this one would have slipped into the training pairs. It was fixed before that experiment was processed.
  - **The check now:** a scan is excluded when its ice fraction is more than **30% away from the experiment's
    median**. Real change over 7 days is far smaller. Excluded scans are left out of pairs and out of the
    settling measurement.
  - **`RG_light_grad_40_8` has 39 scans.**
    - Steps 0→37 each change about 3% of voxels, but step 37→38 changes **11%**. So scan 38 comes *after*
      the documented 148–164 h gap (probably at 164 h), and its t × 4 h = 152 h label is wrong.
    - It's excluded explicitly (`KNOWN_TIME_GAPS` in `01_make_pairs.py`) and this experiment's pairs were
      rebuilt. It's held out, so training is unaffected.
    - Its Stage 1 curves still plot scan 38 at "152 h".
  - **Stage 1 metrics** for `RG_light_iso_3` are computed on every scan, so its curves show a spike at 104 h.
    That spike is the broken scan, not real snow behaviour.

---

## 3. Setup, hardware, git

```bash
cd /home/ubuntu/us-west-3-fs/sahithi/_exp/code
source .venv/bin/activate        # Python 3.10 virtualenv (no conda on this machine)
pip install -r requirements.txt  # torch 2.6 (CUDA 12.4), zarr 2.18 (<3), numcodecs, numpy, scipy,
                                 # scikit-image, matplotlib, pandas, imageio, pillow
```
- **Hardware:** 1× NVIDIA H100 80 GB, 221 GB RAM, 26 CPU cores.
- **GitHub:** https://github.com/sahithinamala/snow-metamorphism-diffusion (branch `main`).
  - **In git:** all code, this README, and the small outputs (figures, csv tables, logs, json).
  - **Not in git** (`.gitignore`): `.venv/`, training cube pairs (`patches_*.npz`, `outputs/stage4/pairs/`),
    generated samples (`samples.npz`) and model checkpoints (`*.pt`). They're too large for GitHub's 100 MB
    file limit. All except the checkpoints are regenerated by the scripts; checkpoints need retraining.

---

## 4. Repository layout

```
README.md, requirements.txt, .gitignore
snowlib/                       shared library, used by every stage
  dataset.py                   paths, constants, open_experiment(), Experiment (decodes conditions from the name,
                               cond_vector() for Stage 4), load_scan(), center_crop()
  metrics.py                   ice_fraction, snow_density, surface area (marching cubes), ssa, optical_diameter,
                               n_ice_pieces, vertical_profile, change between scans, surface_per_ice_voxel
  alignment.py                 measure_z_shifts() (settling per height per 4 h step), track_z() (follow snow down)
  torch_data.py                PyTorch datasets: CubePairs (Stage 2), Cubes (Stage 3), CondPairs (Stage 4+)
  models.py                    UNet3D (Stage 2); timestep_embedding, ResBlock, DenoiserUNet3D (Stage 3+)
  diffusion.py                 cosine/linear schedules, Diffusion: q_sample, loss (ε or v), to_x0_eps,
                               sample (DDPM, 1000 steps), sample_fast (DDIM, e.g. 100 steps)
  physics.py                   physics baseline: coarsen() (blur + volume-preserving threshold), ArrheniusRate,
                               physics_cube() (physics forecast as an input channel, §10.10)
  conditional.py               condition features (v1/v2), CondDiffusion sampler with classifier-free guidance, CondUNet
  splits.py                    held-out split specs: "-8" (temperature), "grad:40" (gradient), "type:FC" (snow type)
stage1_explore/                00_download, 01_inspect, 02_visualize, 03_metrics, 04_render3d, 05_compare
stage2_baseline/               01_alignment, 02_make_patches, 03_train, 04_evaluate
stage3_diffusion/              01_forward_diffusion, 02_train_ddpm, 03_sample, 04_validate, 05_make_multi_cubes (v2 data)
stage4_conditional/            01_make_pairs (--all_k: all 24 horizons), 02_train (--kind diffusion | unet,
                               --physics_cal, --pairs_dir), 03_demo, 05_score, 06_select
stage5_research/               01_calibrate_physics, 02_evaluate, 03_rollout, 04_settling
run_pipeline.sh                unattended Stage 3 validation -> data -> Stage 4 -> Stage 5 (tmux, §13a)
run_stage1_all.sh              Stage 1 on all experiments + comparison (tmux)
run_improve.sh, run_improve2.sh  Stage 4 improvement rounds 1 and 2 (§10.7, §10.8)
run_next.sh                    follow-up run: Stage 3 v2, warm start, 40 K/m split, rollouts (§13a)
run_physics.sh                 physics channel alone on C3's 5 horizons -> score -> select -> Stage 5 (§10.11, §11.11)
run_physics_allk.sh            physics-guided diffusion on all 24 horizons -> score -> select -> Stage 5 (§10.10, §11.10)
outputs/
  stage1/<exp>/                Stage 1 figures + metrics.csv
  stage2/<exp>/                z_shifts.npz, alignment_check.png, patches_k6_n64.npz, run_k6/ (model, curves, eval)
  stage3/                      forward_process.png, ddpm_uncond_eps/ (run 1), ddpm_uncond_v/ (run 2), ddpm_v2_all/ (v2)
  stage4/                      alignment/<exp>.npz, pairs/<exp>.npz, pairs_allk/ (all horizons, local only),
                               diffusion_*/ and unet_*/ runs, improve*/ (selection scores)
  stage5/                      physics_calibration.*, per_cube.csv, summary.csv, figures; rollout/ (§11.8), settling/ (§11.9)
  stage5_grad40/               the 40 K/m held-out split (§11.7)
  stage5_phys_allk/            Stage 5 with the physics-guided all-horizon model (§11.10)
  stage5_phys/                 Stage 5 with the physics-only model (§11.11)
  stage1/_comparison/          cross-experiment comparison (§7.4)
  pipeline/                    pipeline.log + one log per pipeline step
  download_logs/               one log per downloaded experiment
```
Scripts add the project root to `sys.path` themselves, so run them from the project folder:
`python stage2_baseline/03_train.py ...`.

---

## 5. Glossary of concepts

| term | meaning |
|---|---|
| **voxel** | 3D pixel. Here an 8.5 µm cube that is either ice (1) or air (0) |
| **scan / time step** | one complete 3D image; scans are 4 h apart |
| **cube / patch, 64³** | a 64 × 64 × 64-voxel piece cut out of a scan, 0.54 mm wide, a few grains. Training unit for all models |
| **settling** | the snow column compacting downward over time. Nearly 0 at the bottom, largest at the top |
| **tracking** | following a piece of snow through the settling, so "now" and "later" cubes contain the same snow |
| **pair** | one training example: (cube now, same snow Δt later) [+ conditions in Stage 4] |
| **train / val split** | train on x < 800, validate on x ≥ 864 (a 64-voxel gap), so validation snow is never seen in training |
| **held-out condition** | Stage 5: whole experiments (all −8 °C runs) left out of training completely |
| **ice fraction** | share of voxels that are ice (~0.1 for this snow) |
| **density** | ice fraction × 917 kg/m³ |
| **SSA** | specific surface area = ice surface area / ice mass (m²/kg). High = thin, detailed; low = rounded, coarse |
| **surface per ice voxel** | SSA proxy used for small cubes: marching-cubes surface area / number of ice voxels |
| **optical diameter** | 6 / (917 · SSA): the diameter of spheres with the same SSA, an intuitive "grain size" |
| **marching cubes** | algorithm that builds a smooth triangle mesh of the ice surface, used for areas and 3D renders |
| **IoU** | intersection over union of ice: \|pred ∧ true\| / \|pred ∨ true\|. 1 = identical |
| **change recall** | of the voxels that really changed, the share the method got right. Copying scores 0 |
| **SSA ratio** | predicted surface / true surface. 1 = right; > 1 too detailed; < 1 too smooth |
| **BCE** | binary cross-entropy: the standard loss for predicting 0/1 per voxel |
| **U-Net** | encoder–decoder CNN with skip connections. Sees context, keeps fine detail |
| **diffusion model (DDPM)** | learns to remove noise step by step; generating = start from noise and denoise 1,000 times |
| **forward process** | x_t = √ᾱ_t · x0 + √(1−ᾱ_t) · ε: real data gradually buried in Gaussian noise ε |
| **ᾱ_t (alpha-bar)** | share of the original signal left at noise level t: 1 → 0 |
| **noise schedule** | how fast ᾱ falls with t. *Cosine* (used) is gradual; *linear* (original DDPM) is too fast for small volumes |
| **ε-prediction** | the network predicts the noise. Unstable at very high noise for our data (see Stage 3) |
| **v-prediction** | the network predicts v = √ᾱ·ε − √(1−ᾱ)·x0. Stable at every noise level |
| **EMA** | exponential moving average of the weights (0.999). Smoother, better samples |
| **DDIM** | sampler that skips noise levels (e.g. 100 instead of 1,000), with the same trained model |
| **conditioning** | extra inputs that steer the model: the snow now (as a channel) and [temperature, gradient, Δt] (as a vector) |
| **augmentation** | random y/x flips and y↔x swaps of training cubes. Never along z, because gravity and the gradient act along z |

---

## 6. Roadmap and status

| stage | goal | status |
|---|---|---|
| 1 Understand | download, open, visualise, quantify change every 4 h | **done** for DF_light_grad_10_3; **running on all 20** + cross-experiment comparison (§7.4) |
| 2 Baseline | 3D U-Net: cube now → same snow 24 h later | **done** |
| 3 Diffusion | unconditional DDPM: noise, ε/v-prediction, loss, sampling | **done**: run 1 (ε) failed, diagnosed; run 2 (v) generates realistic snow (§9.6); v2 on all training experiments (§9.8) |
| 4 Conditioning | + initial structure, temperature, gradient, Δt | **done**, then **improved** by an automated loop (§10.6–10.8); warm start from Stage 3 v2 tried, not better (§10.9); physics-guided input channel tried: ties C3 alone, worse with all horizons (§10.10, §10.11) |
| 5 Research | hold out −8 °C, compare diffusion vs U-Net vs physics vs real | **done**: v1 (§11.4), improved (§11.5), final with ensembles (§11.6); second held-out split 40 K/m (§11.7), rollout vs direct (§11.8), settling drivers (§11.9); physics-guided models (§11.10, §11.11) |

---

### Status snapshot (2026-11-29, 21:40 UTC): all stages complete
| item | state |
|---|---|
| downloads | **all 20 complete** (139 GB unzipped) |
| Stage 1 on all experiments | **done** + comparison (§7.4) |
| Stage 3 rigorous validation | **done** (§9.6): local structure matches, ice amount 23% low and too little variety |
| Stage 4 pairs | **20 / 20** (41,680 train / 10,420 val pairs from 16 training experiments) |
| Stage 4 training + demo | **done** (§10.6) |
| Stage 5 evaluation (v1 models) | **done** (§11.4), archived in `outputs/stage5/v1_models/` |
| Stage 4 improvement loop | **done**: round 1 winner = C3 with guidance 2 (§10.7) |
| Stage 5 with improved models | **done** (§11.5) |
| Improvement round 2 | **done**: no candidate beat C3 @ w = 2; near miss C4 + schedule (§10.8) |
| Final Stage 5 with ensemble forecasts | **done** (§11.6) |

### Status snapshot (2026-12-01, 10:01 UTC): next-steps run complete (`run_next.sh`)
| item | state |
|---|---|
| Stage 3 v2 (all 16 training experiments, FiLM, 256-ch bottleneck, 40k steps) | **done** (§9.8): ice deficit 23% → 15%, classifier AUC 0.74 → 0.65 |
| Stage 4 warm-started from Stage 3 v2 | **done** (§10.9): better IoU and change recall, worse SSA; **C3 stays the best model** |
| Second held-out split: gradient 40 K/m | **done** (§11.7): diffusion best IoU again (0.571), realistic SSA |
| Autoregressive rollout vs direct | **done** (§11.8): rollout helps up to 48 h, direct is better at 96 h |
| Settling drivers | **done** (§11.9): snow type (DF) is the only driver that helps |

---

### Status snapshot (2026-12-02, 02:40 UTC): physics-guided diffusion (`run_physics_allk.sh`)
| item | state |
|---|---|
| Pairs for all 24 horizons (4 … 96 h) | **done**: 179,856 train / 44,964 val pairs (§10.10) |
| Physics-guided diffusion PA (physics forecast as input channel) | **done** (§10.10): more change recall, worse SSA; **C3 stays the best model** |
| Stage 5 with PA on the same 560 held-out cubes | **done** (§11.10): IoU 0.620 vs C3 0.630, SSA err 0.096 vs 0.081 |
| 5-horizon physics run | stopped at 16k steps (switched to all horizons); kept as `diffusion_v2_phys_5h_stopped16k` |
| Physics channel alone, full 30k on C3's data (P) | **done** (§10.11, §11.11, 2026-12-02 08:26 UTC): **ties C3** (held-out IoU 0.629 vs 0.630); the physics channel is neutral, PA's drop came from the all-horizon set |

---
## 7. Stage 1: Understand the dataset

**Goal:** download the data, open the 3D volumes, *see* the ice and air, and measure how the structure changes
every 4 hours.

### 7.1 Scripts
| script | what it does | time |
|---|---|---|
| `00_download.py <name> …` | download + unzip from PANGAEA (handles tape staging) | 3–15 min each |
| `01_inspect.py <name>` | shape, sizes, chunking, values (prints only) | seconds |
| `02_visualize.py <name>` | slices, zoom, change maps, timelapse gif | 30 s |
| `03_metrics.py <name>` | ice fraction, density, SSA, grain size, pieces, vertical profiles, change per step, for all 42 scans | ~10 min |
| `04_render3d.py <name>` | 3D surface render of a 1.36 mm cube at 0 h and 164 h | ~1 min |

### 7.2 Output files (`outputs/stage1/DF_light_grad_10_3/`)
White = ice, black = air in every image.
- **`slices_over_time.png`:** the whole sample at 0, 32, 64, 96, 128 and 164 h. Top row is a horizontal cut at
  mid-height (11 × 11 mm, seen from above). Bottom row is a vertical cut (11 mm wide × 7.7 mm tall, bottom
  at the bottom).
- **`zoom_over_time.png`:** a 2.55 × 2.55 mm window at the centre, the same 6 times. Individual grains are visible.
- **`zoom_timelapse.gif`:** that window through all 42 scans.
- **`change_maps.png`:** one 4-h step at 5 moments: grey = ice in both scans, green = ice appeared, red = ice
  vanished. Some green/red pairs on opposite sides of a grain are settling (movement), not growth.
- **`render3d.png`:** the ice surface (marching cubes) in a 160³ cube at 0 h and 164 h.
- **`metrics_over_time.png`** + **`metrics.csv`:** 6 panels over time (whole-sample ice fraction; and, on the
  central 400³ cube, density, SSA, optical diameter, number of ice pieces, plus % voxels gained/lost per step).
- **`vertical_profiles.png`** + `.npy`: ice fraction of every horizontal layer. Left: the profile at 6 times.
  Right: the change vs 0 h as a height × time map.

### 7.3 Findings
- **The transformation is clearly visible.** At 0 h: thin needles and broken branches. At 164 h: fewer,
  thicker, rounded grains.
- **Numbers over 7 days** (central 400³ cube):

  | | 0 h | 164 h | change |
  |---|---|---|---|
  | SSA | 64.7 m²/kg | 37.7 m²/kg | −42%, smooth monotonic decay: the clearest signal |
  | optical grain diameter | 101 µm | 174 µm | coarsening |
  | density | 85 kg/m³ | 107 kg/m³ | mostly from settling |
  | ice pieces | 283 | 124 | small fragments vanish or merge |
- **Each 4-h step is a small edit.** 0.8–2.8% of voxels flip per step, with gained ≈ lost: ice is moved
  around by vapour, not created or destroyed. Change is fastest around 60–100 h.
- **The snow settles.**
  - Comparing consecutive scans by phase correlation, the structure shifts **along z only**, by about
    0.3 voxel per 4 h near z = 0 and up to 4–5 voxels per 4 h near the top. So z = 0 is the fixed bottom.
  - The right panel of `vertical_profiles.png` shows it as downward-sloping stripes. The top ~1 mm loses
    ice as the column sinks below it.
  - **Consequence:** a fixed (z, y, x) position does *not* follow the same grain over time.

---

### 7.4 Stage 1 on all experiments + comparison
```bash
tmux new-window -t snow -n stage1 'bash run_stage1_all.sh'   # already running
python stage1_explore/05_compare.py                           # runs automatically at the end
```
- **`run_stage1_all.sh`:**
  - For each of the 20 experiments, it waits until the download has finished and skips any experiment that
    already has `metrics.csv`.
  - It then runs `02_visualize`, `03_metrics` and `04_render3d`, 3 experiments at a time (about 10–12 min each).
  - Each experiment's figures go to `outputs/stage1/<exp>/`, exactly as in §7.2.
- **`05_compare.py`** puts all experiments side by side in `outputs/stage1/_comparison/`:
  - `metrics_all.png`: SSA, optical diameter, density and ice pieces vs time, with one row per question:
    - effect of the **gradient** (DF light at −3 °C; RG light at −3 °C)
    - effect of **temperature** (RG light at −3, −8 and −17 °C, with line style = gradient)
    - effect of **snow type and density** (DF, RG, FC, DH, light vs dense)
  - `ssa_decay_summary.png`: % SSA lost over the experiment, as one bar per experiment.
  - `start_end_gallery.png`: the centre 2.55 mm window at the first and last scan, for every experiment.
  - `summary.csv`: start and end SSA, optical diameter and density, the largest change in one step, and
    settling at the top.
- **Empty scans** now give NaN metrics instead of crashing (`metrics.summary`).
- **The broken 104 h scan of `RG_light_iso_3`** is not empty, so it shows up as a spike in that experiment's
  curves (§2.6).
**Results across all 20 experiments** (`outputs/stage1/_comparison/`, SSA on the central 400³ cube):

| SSA lost over 7 days | 0 K/m | 10 K/m | 40 K/m | 100 K/m |
|---|---|---|---|---|
| DF light, −3 °C | 34% | 42% | 58% | **67%** |
| RG light, −3 °C | 10% | 18% | 27% | 31% |
| RG light, −8 °C (held out) | – | 11% | 18% | 17% |
| RG light, −17 °C | – | 6% | 9% | 8% |
| RG dense, −3 °C | – | 8% | **−5%** | **−29%** (SSA rises) |

Other starting points: DF_light_iso_8 lost 29%, DH lost 26% and FC lost 9%. FC and DH start at only 22–26 m²/kg,
against 65 m²/kg for DF.

1. **A temperature gradient speeds up the transformation strongly.** In the gallery, DF at 40–100 K/m ends as
   large angular faceted crystals, the start of depth hoar.
2. **Colder snow changes more slowly, consistently across all gradients.** −8 °C falls between −3 and −17 °C,
   which is the interpolation that Stage 5 tests.
3. **Snow type matters most.** Fresh DF snow transforms far more than already-aged FC, DH or RG.
4. **A strong gradient can *increase* SSA.**
   - RG light at 100 K/m rises from 32 to 34 m²/kg in the first 20 h before falling.
   - RG dense at 40 and 100 K/m ends with higher SSA and smaller grains than it started with.
   - New faceted crystal growth is adding surface, not just rounding it off. That's real gradient
     metamorphism, and a pure curvature (rounding) model can't represent it.
5. **Density:** DF densifies from settling (76–91 → 97–124 kg/m³). RG light at 100 K/m *loses* density in the
   centre cube (239 → 224 kg/m³), consistent with the gradient carrying ice away.
6. **Data artefacts are visible as expected:** the spike at 104 h in RG_light_iso_3 is the broken scan.

---

## 8. Stage 2: Simple prediction baseline

**Goal:** before diffusion, build a small network that predicts a future microstructure, and learn the
machinery: loading 3D data, creating training samples, a loss, training, and evaluation.

### 8.1 Scripts
```bash
python stage2_baseline/01_alignment.py    DF_light_grad_10_3          # measure settling + check (~3 min)
python stage2_baseline/02_make_patches.py DF_light_grad_10_3 --k 6    # cube pairs now -> +24 h (~6 min)
python stage2_baseline/03_train.py        DF_light_grad_10_3 --k 6    # train 3D U-Net (~13 min)
python stage2_baseline/04_evaluate.py     DF_light_grad_10_3 --k 6    # compare with baselines (~3 min)
```

### 8.2 Step 1: undoing the settling (`snowlib/alignment.py`)
- **Measure:** for each pair of consecutive scans, cut 7 horizontal slabs (128 thick, 384 × 384 wide) at
  different heights. Phase cross-correlation (FFT-based, ¼-voxel precision) finds how far each slab moved in z.
  Interpolating between slab heights gives the shift d_t(z).
- **Track:** snow at height z at scan t sits at z − d_t(z) at scan t+1. Repeat for k steps.
- **x/y shifts** are below 0.5 voxel, so they're ignored.
- **Check** (`alignment_check.png`): the IoU between a cube and the "same" cube k scans later.

  | Δt | same coordinates | tracked |
  |---|---|---|
  | 4 h | 0.56 | **0.82** |
  | 12 h | 0.19 | **0.59** |
  | 24 h | 0.08 | **0.39** |
  | 48 h | 0.04 | **0.20** |
- **Total sinking:** the top sinks 170 voxels (1.4 mm, ~19% of the height). Settling speeds up over the
  first ~40 h, then stays at about 4 voxels per 4 h at the top.
- **Tried and rejected:** an extra per-cube local registration made the IoU *worse* (0.48 → 0.31 at 24 h).
  Residual shifts after global tracking are only ~0.3 voxel per step, so the leftover IoU loss is real
  structural change.

### 8.3 Step 2: training samples (`02_make_patches.py`)
- **For every start scan t = 0 … 35:** input = a random 64³ cube from scan t; target = the same snow
  k = 6 scans (24 h) later, at the tracked height.
- **Training covers all snow ages**, not just t = 0. That gives 36× more data and covers both fresh and aged snow.
- **Split by position:** train x < 800 (400 cubes per t), val x ≥ 864 (80 per t). 14,400 train / 2,880 val
  pairs in total.
- **Stored bit-packed** (8 voxels per byte): 1.1 GB instead of 9 GB.
- Each scan is read from disk once (a cache keeps scans t … t+k in RAM).

### 8.4 Step 3: model and training (`snowlib/models.py: UNet3D`, `03_train.py`)
- **Network:** a 3D U-Net with channels 16-32-64-128 and **1.5 M parameters**.
  - Shapes for a 64³ input: 64³×16 → 32³×32 → 16³×64 → 8³×128 → back up to 64³ → 1 output channel (logits).
  - Skip connections make "copy the input" easy, so capacity goes into the edits.
- **Loss:** BCE between the logits and the real future (0/1 per voxel).
- **Optimiser:** AdamW at lr 2e-3 with a one-cycle schedule, batch 16, bf16 autocast, 6,000 steps (~13 min on the H100).
- **Augmentation:** random y and x flips and y↔x swaps, never z.
- **Checkpoint:** the one with the lowest validation BCE (step 5,250).
- **Training curves** (`training_curves.png`):
  - The loss falls fast in the first 500 steps (learning "mostly copy"), then slowly.
  - Train and val stay close, so there's no overfitting.
  - Val IoU crosses the copy baseline at about 700 steps and levels off at 0.46–0.47.

### 8.5 Step 4: evaluation (`04_evaluate.py`)
**Three predictors:**
- **copy:** nothing changes.
- **smooth:** Gaussian blur and threshold. σ = 1 was tuned on training cubes.
- **U-Net:** probability > 0.5.

**Results** (mean over 2,880 validation cubes, predicting +24 h):

| method | voxel acc | ice IoU | change recall | ice-frac error | SSA ratio |
|---|---|---|---|---|---|
| copy | 0.919 | 0.420 | 0.00 | 0.011 | 1.08 |
| smooth (σ=1) | 0.920 | 0.420 | 0.02 | 0.011 | 1.06 |
| 3D U-Net | **0.930** | **0.431** | **0.32** | 0.022 | **1.03** |

**Interpretation:**
- **Voxel accuracy is misleading.** About 90% of voxels are air that stays air, so copying already gets 92%.
- **The U-Net learns real change.** It gets 32% of the changing voxels right, and its SSA is the closest to the truth.
- **The U-Net's output is blurry** (`examples.png`).
  - Where it's unsure where an edge will be, it predicts ~50% along the whole uncertain area.
  - Thresholding then deletes uncertain ice, which doubles the ice-fraction error.
  - This is the built-in limit of predicting one *average* future with a per-voxel loss, and the reason for diffusion.
- **IoU in the training log vs this table:** the log pools all voxels (copy = 0.435), while this table averages per cube (0.420).

---

## 9. Stage 3: Diffusion model (unconditional)

**Goal:** implement a small diffusion model and learn forward diffusion, reverse diffusion, noise
prediction, the training loss, and sampling new structures. Here the model learns *what snow looks like*.
It generates brand-new 64³ snow cubes from pure noise, without being told what to generate.

### 9.1 Scripts
```bash
python stage3_diffusion/01_forward_diffusion.py            # visualise noising + schedules (seconds)
python stage3_diffusion/02_train_ddpm.py --pred v          # train denoiser, 20k steps (~60 min)
python stage3_diffusion/03_sample.py --run outputs/stage3/ddpm_uncond_v --n 64   # generate + check (~5 min)
```

### 9.2 The maths (all in `snowlib/diffusion.py`)
- **Scaling:** air = −1, ice = +1. Generated values > 0 count as ice.
- **Forward process** (fixed, nothing learned): `x_t = √ᾱ_t · x0 + √(1 − ᾱ_t) · ε`, with ε ~ N(0, 1),
  t = 0 … 999. You can jump to any noise level t directly.
- **Cosine schedule** (Nichol & Dhariwal 2021): ᾱ falls smoothly over all 1,000 steps, reaching 0.5 at t ≈ 500.
  - The original linear schedule hits ≈ 0 by t ≈ 500, so half the steps would be pure noise.
  - See `outputs/stage3/forward_process.png`. Its bottom row shows that thresholding the noisy cube loses the
    structure by t ≈ 500, which is why a learned denoiser is needed.
- **Training step:**
  1. Take a real cube x0, a random t and random noise ε, and make x_t.
  2. The network sees (x_t, t) and predicts a target: ε (ε-prediction) or v = √ᾱ·ε − √(1−ᾱ)·x0 (v-prediction).
  3. Loss = MSE(target, prediction).
- **Reverse step** (`sample`):
  1. From the prediction, get the guess of the clean cube x̂0 and the noise ε̂.
  2. Clamp x̂0 to [−1, 1].
  3. x_{t−1} = posterior mean(x̂0, x_t) + σ_t · z (fresh noise, except at the last step).
  4. Repeat 1,000 times starting from pure noise.
- **Fast sampling** (`sample_fast`, DDIM): visit only e.g. 100 evenly spaced noise levels and jump between them.
  About 10× faster with the same model. η = 1 keeps DDPM-like randomness.

### 9.3 The denoiser (`snowlib/models.py: DenoiserUNet3D`)
- **Network:** a U-Net with residual blocks, channels 32-64-128-128, **6.3 M parameters**.
- **It is told the noise level t:**
  - t is turned into a sinusoidal embedding (sines and cosines at many frequencies), passed through an MLP,
    and added inside every residual block.
  - Removing heavy noise is a different job from removing light noise.
- **Conditioning slots for Stage 4:** `in_ch` (extra input channels) and `cond_dim` (a condition vector, added to the same embedding).
- **Output layer starts at zero**, so the model starts by predicting "no noise".

### 9.4 Training details (`02_train_ddpm.py`)
- **Data:** 28,800 real cubes (both halves of the Stage 2 pairs), with y/x augmentation.
- **Optimiser:** AdamW at lr 2e-4 with 500-step warm-up, batch 16, bf16, gradient clipping at 1.0,
  20,000 steps, about 60 min.
- **EMA** of the weights (decay 0.999) is used for validation and sampling.
- **Validation:** the loss on 256 fixed val cubes at 5 fixed noise levels (t = 10, 100, 300, 600, 900),
  with the same noise every time so the numbers are comparable.

### 9.5 How generated snow is judged (`03_sample.py`)
There is no "right answer" for a randomly generated cube, so we compare **distributions** over many cubes.
- **Gallery:** generated vs real middle slices.
- **Statistics:** histograms of ice fraction, surface per ice voxel (∝ SSA) and the number of ice pieces,
  for 64 generated cubes vs 256 real validation cubes. The y-axis is density, so the different counts are comparable.
- **Reverse process:** the model's current guess of the clean cube at t = 999 … 0, showing structure emerging.
- **Memorisation check:** the highest IoU between each generated cube and 4,000 training cubes, compared with
  the same number for real held-out cubes. A copy would score ~1.
- **3D render** of one generated cube.

### 9.6 Rigorous validation (`04_validate.py`)
```bash
python stage3_diffusion/04_validate.py --run outputs/stage3/ddpm_uncond_v --n 512   # ~1 h (full 1000-step sampler)
```
The 3 histograms of 64 cubes in §9.5 are a first look. This script tests realism properly, on **512 generated vs
512 real** cubes. Results go to `<run>/validation/`.
1. **Scalar descriptors + Kolmogorov–Smirnov tests:** ice fraction, surface per ice voxel, ice pieces, and the
   Euler number (connectivity). KS p > 0.05 means no detectable difference.
2. **Two-point correlation S₂(r)** along z, y and x: the chance that two voxels r apart are both ice. It encodes
   grain size and spacing (`s2.png`).
3. **Chord-length distributions** along z, y and x, for ice (grain thickness) and air (pore size). Runs cut by
   the cube border are excluded (`chords.png`).
4. **Real-vs-fake classifier:** a small 3D CNN trained to tell them apart, scored on 256 unseen cubes.
   Accuracy ≈ 0.5 means indistinguishable to it; ≈ 1 means it found a systematic difference.
5. **Memorisation:**
   - the best IoU with *all* 28,800 training cubes
   - the best IoU with 1,000 training cubes under *any 3D shift* (FFT cross-correlation)
   - both compared with the same numbers for real unseen cubes

**Results** (512 generated, using the full 1,000-step DDPM, vs 512 real validation cubes; `outputs/stage3/ddpm_uncond_v/validation/`):

| check | real | generated | verdict |
|---|---|---|---|
| ice chord length z / y / x (grain thickness, voxels) | 10.9 / 11.7 / 11.9 | 10.5 / 11.5 / 11.4 | ✓ KS D ≤ 0.03 |
| air chord length z / y / x (pore size) | 18.6 / 18.2 / 19.2 | 19.9 / 19.4 / 18.3 | ✓ KS D ≤ 0.06 |
| S₂(r) first ~8 voxels (grain scale) | | | ✓ curves overlap |
| surface per ice voxel | 0.345 ± 0.084 | 0.343 ± 0.044 | ✓ mean; spread too narrow |
| ice pieces / Euler number | 5.9 / 5.6 | 6.2 / 6.0 | ✓ close |
| **ice fraction** | **0.110 ± 0.055** | **0.085 ± 0.027** | ✗ −23%, half the spread; almost no cubes above 0.15 |
| S₂(r) tail (r > 15) | | lower | ✗ the same ice-amount deficit |
| KS tests (all 4 scalars) | | | p < 0.001: differences detectable at n = 512 |
| real-vs-fake classifier (256 unseen cubes) | | | accuracy 0.68, AUC 0.74: detectable, not trivially |
| memorisation: best IoU vs all 28,800 training cubes | 0.245 (real unseen) | 0.237 | ✓ no copies |
| memorisation, any 3D shift (1,000 cubes) | 0.273 | 0.271 | ✓ |

**Interpretation**
- **The local microstructure is learned.** Grain thickness, pore size, surface per ice and connectivity all match.
- **What's wrong is global:** the model under-produces ice and avoids dense patches.
  - This is "mode-seeking", a known weakness of small diffusion models trained briefly.
  - It is the main thing the classifier can detect.
- **For Stage 4 this matters less,** because there the current snow cube is given as an input, which pins the
  ice amount. Stage 5's ice-fraction error is where it would show up.
- **Possible fixes:** longer training, a larger network, or training on all 20 experiments.

**Sampler finding (DDIM is biased here).**
- With the same v-model, fewer sampling steps give systematically **less ice**:

  | sampler | ice fraction |
  |---|---|
  | DDIM 20 steps | 0.003 |
  | DDIM 100 steps | 0.051 |
  | DDIM 250 steps | 0.078 |
  | full 1,000-step DDPM | 0.091 |
  | real snow | 0.108 |
- Spacing the steps more densely at high noise helps, but only partly (0.066 at about 100 steps).
- The cause: the layout is decided in the first, noisiest steps, and big evenly spaced jumps rush through them.
- **So all reported results use the full 1,000-step sampler.** `sample_fast` remains for quick looks only.

### 9.7 Findings
**Run 1, ε-prediction** (`outputs/stage3/ddpm_uncond_eps/`):

| | real snow | generated | |
|---|---|---|---|
| surface per ice voxel | 0.342 ± 0.068 | 0.345 ± 0.031 | ✓ shapes realistic |
| ice fraction | 0.108 ± 0.052 | **0.255** ± 0.074 | ✗ 2.4× too much ice |
| separate pieces / cube | 5.6 ± 2.5 | **18.9** ± 4.2 | ✗ too many |
| best IoU vs training cubes | 0.22 | 0.22 | ✓ no memorisation |

**Diagnosis:**
- At t = 999, ᾱ = 2.4 × 10⁻⁹. Recovering x̂0 from an ε guess divides by √ᾱ, which **amplifies errors ~20,000×**.
- **With clamping,** x̂0 becomes ±1 at random at high noise, so samples drift toward 50% ice (0.255).
- **Without clamping,** values explode to ±120 and cubes come out either all ice or all air (per-cube sd 0.35).
- **A more stable reverse-step formula** (the posterior mean written in terms of x̂0, with no 1/√α) changed
  nothing. So the error is in the *model's predictions* at high noise, not in the sampler.
- This also explains why run 1's validation loss was highest at t = 10. ε-prediction is badly conditioned at
  *both* ends of the schedule.

**Fix: v-prediction** (Salimans & Ho 2022, also used in Stable Diffusion 2).
- x̂0 = √ᾱ·x_t − √(1−ᾱ)·v and ε̂ = √(1−ᾱ)·x_t + √ᾱ·v, with no division by small numbers.
- A round-trip test with perfect predictions at t = 990 gave x0 error 1e-7 (v) vs 1e-5 (ε).

**Run 2, v-prediction** (`outputs/stage3/ddpm_uncond_v/`):
- The validation loss is now highest at high noise (t900 ≈ 0.062), where the model must invent the overall
  layout from almost nothing. That's the sensible place for the difficulty.
- At the end of training (step 20,000, 60 min): t10 0.019, t100 0.002, t300 0.007, t600 0.018, t900 0.062.
- **Samples: the fix works.** 64 generated cubes vs 256 real validation cubes (`statistics.png`, `gallery.png`):

  | | real snow | run 1 (ε) | **run 2 (v)** |
  |---|---|---|---|
  | ice fraction | 0.108 ± 0.052 | 0.255 ± 0.074 ✗ | **0.091 ± 0.027** ✓ |
  | surface per ice voxel | 0.342 ± 0.068 | 0.345 ± 0.031 | **0.333 ± 0.044** ✓ |
  | separate pieces / cube | 5.6 ± 2.5 | 18.9 ± 4.2 ✗ | **6.6 ± 2.5** ✓ |
  | best IoU vs training cubes | 0.22 (real held-out) | 0.22 | **0.21** ✓ no memorisation |
  - **The averages now match real snow,** and the histograms overlap; run 1's were shifted far right.
  - **It makes new snow:** the closest training cube to a generated one is no more similar than for real
    unseen snow.
  - **Remaining gap: too little variety.** Generated cubes have slightly less ice on average (0.091 vs 0.108)
    and less spread (sd 0.027 vs 0.052).
    - The model rarely produces the very dense or very empty cubes, or the very high-surface ones, that real
      snow sometimes has.
    - This "mode-seeking" behaviour is common in small diffusion models.
    - Possible fixes: longer training, a larger model, or more varied data. Stage 4 will train on 16 experiments.

**Lesson:** the textbook choice (ε) implicitly assumes data roughly centred on 0. Our data is ~90% air
(mostly −1), and the cosine schedule's final steps are extreme. The parameterisation is a real design choice.

### 9.8 Stage 3 v2: more data, bigger model (`05_make_multi_cubes.py`, `outputs/stage3/ddpm_v2_all/`)
The §9.6 fix list said: longer training, a larger model, more varied data. v2 does all three.
```bash
python stage3_diffusion/05_make_multi_cubes.py --holdout -8          # real cubes of the 16 training experiments
python stage3_diffusion/02_train_ddpm.py --data outputs/stage3/cubes_holdout-8.npz --ch 32,64,128,256 --film \
       --steps 40000 --out outputs/stage3/ddpm_v2_all
python stage3_diffusion/04_validate.py --run outputs/stage3/ddpm_v2_all --data outputs/stage3/cubes_holdout-8.npz --n 512
```
- **Data:** every distinct 64³ cube (the "now" and the "future" cube of every Stage 4 pair) from the 16 training
  experiments: **82,667 train / 20,680 val cubes** (v1: 28,800 from one experiment). The −8 °C experiments are
  still excluded, so a Stage 4 model warm-started from it never sees the test snow.
- **Model:** the Stage 4 v2 architecture without conditions: FiLM blocks, channels 32/64/128/**256**, 12.7 M
  parameters (v1: 6.3 M). Same architecture means its weights can be loaded into Stage 4 (§10.9).
- **Training:** 40,000 steps (v1: 20,000), ~7 h. Validation loss was still falling slowly at the end
  (t = 900: 0.0838 at 10k → 0.0776 at 40k).

**Validation** (512 generated vs 512 real val cubes; `outputs/stage3/ddpm_v2_all/validation/`). The real cubes
now come from all 16 experiments, so they are denser and coarser than in §9.6; compare each column within its own run.

| check | real | generated | v1 for comparison (§9.6) |
|---|---|---|---|
| ice chord z / y / x (grain thickness) | 15.6 / 16.2 / 16.1 | 15.0 / 16.0 / 15.8 | ✓ KS D ≤ 0.04 (v1 ≤ 0.03) |
| air chord z / y / x (pore size) | 17.4 / 17.6 / 17.7 | 19.5 / 20.1 / 20.0 | ~ pores ~12% too large, KS D ≈ 0.085 (v1 ≤ 0.06) |
| surface per ice voxel | 0.226 ± 0.081 | 0.227 ± 0.046 | ✓ mean exact; spread still too narrow |
| **ice fraction** | **0.249 ± 0.131** | **0.212 ± 0.069** | deficit **−15%** (v1 −23%); spread still about half |
| ice pieces / Euler number | 4.8 / 3.5 | 6.2 / 5.7 | ✗ generated ice more fragmented (v1 was close) |
| real-vs-fake classifier | | | accuracy **0.59**, AUC **0.65** (v1 0.68 / 0.74): harder to tell apart |
| memorisation, best IoU vs all 82,667 train cubes | 0.402 (max 0.80) | 0.362 (max 0.57) | ✓ no copies |
| memorisation, any 3D shift (1,000 cubes) | 0.394 (max 0.70) | 0.359 (max 0.55) | ✓ |

**Interpretation**
- **More data + a bigger model helped the main weakness.** The ice deficit shrank from 23% to 15%, and the
  real-vs-fake classifier does clearly worse (AUC 0.74 → 0.65).
- **Not fixed: variety.** The spread of ice fraction and surface is still about half the real one. The model still
  avoids very dense and very empty cubes ("mode-seeking").
- **New weakness: fragmentation.** Generated cubes have more separate ice pieces (6.2 vs 4.8) and slightly larger
  pores, as if thin ice bridges are missing. The varied training snow (DF needles to dense RG) is harder to model
  than one experiment.
- **No memorisation:** generated cubes are *less* similar to training cubes than real unseen cubes are.

---

## 10. Stage 4: Environmental conditioning

**Goal:** give the model the initial snow structure, the temperature, the temperature gradient and the
prediction time, and train it to generate the future structure.

### 10.1 Scripts
```bash
python stage4_conditional/01_make_pairs.py                             # all experiments; waits for downloads
python stage4_conditional/02_train.py --kind diffusion --holdout -8   # conditional diffusion (~2.5 h)
python stage4_conditional/02_train.py --kind unet      --holdout -8   # conditional U-Net baseline (~30 min)
python stage4_conditional/03_demo.py  --holdout -8                    # does it respond to the conditions?
```

### 10.2 How conditioning works
```
inputs:  noisy future cube x_t  ┐
         snow now (±1)          ┘→ 2 input channels
         noise level t          ┐
         [temperature, gradient, Δt]  ┘→ embeddings added inside every residual block
output:  v  → after sampling: the snow Δt later
```
- **The condition vector** (`Experiment.cond_vector`), with each value scaled to about 0–1 so none dominates:
  - temperature: −T / 20, so −3 °C → 0.15 and −17 °C → 0.85
  - gradient: G / 100
  - prediction time: Δt / 96 h
- **Snow type and density are not given as numbers.** The model sees them directly in the initial structure.
- **Many futures:** different starting noise gives different, equally plausible futures. How much they vary
  shows the model's uncertainty.

### 10.3 Training pairs (`01_make_pairs.py`)
1. **Wait** until the experiment's download has finished.
2. **Load all scans into RAM** (64 GB, about 30–90 s with 8 threads).
3. **Check for empty or broken scans** (ice fraction < 20% of the median). They're excluded from pairs, and
   settling steps that touch them use their neighbours' average.
4. **Measure the settling** for this experiment, saved to `outputs/stage4/alignment/<exp>.npz`.
5. **Cut pairs** for horizons **Δt ∈ {4, 12, 24, 48, 96} h** (k = 1, 3, 6, 12, 24 scans) and every valid start
   scan t: 16 cubes from the train side and 4 from the val side, with the conditions attached.
   - That's about 3,280 pairs per experiment, saved to `outputs/stage4/pairs/<exp>.npz`.
   - Random seeds come from the experiment name (crc32), so runs are reproducible.

### 10.4 Training (`02_train.py`)
- **`--holdout -8`** removes all 4 experiments at −8 °C completely; they're only used in Stage 5. That leaves
  16 training experiments, about 42,000 training pairs.
- **Validation:** the val side of the 16 training experiments (same conditions, unseen snow).
- **Both models have the same network:** channels 32-64-128-256, **12.6 M parameters**, both trained from scratch.

  | | diffusion | U-Net baseline |
  |---|---|---|
  | input | [noisy future, snow now] | [snow now] |
  | output / loss | v, MSE | ice logits, BCE |
  | noise level | random t | always 0 |
  | steps / lr | 30,000 / 2e-4 | 10,000 / 1e-3 |
  | weights used for testing | EMA | EMA |
- **No pretrained model:** a search (Nov 2026) found nothing suitable.
  - The closest is a 3D diffusion model for porous *rock* (PoreGen/DiffSci), with weights unclear.
  - The others are medical CT/MRI latent diffusion models (NVIDIA MAISI, MONAI BraTS) trained on very different
    data.
  - Warm-starting from our own Stage 3 model is a possible extra experiment.

### 10.5 Demo (`03_demo.py`)
The same 24 starting cubes are predicted under different requested conditions (−3 vs −17 °C, 0 vs 100 K/m,
Δt 4–96 h).
- **Expected behaviour:** the surface should fall with Δt, and fall faster when warmer.
- Also shows 4 different sampled futures of the same input.

### 10.6 Findings
**Settling across all 20 experiments** (total over the experiment, in voxels; `outputs/stage4/alignment/`):

| experiment | top | bottom | | experiment | top | bottom |
|---|---|---|---|---|---|---|
| DF_light_iso_3 | 144 | 8 | | RG_light_iso_3 | 0 | 0 |
| DF_light_grad_10_3 | 170 | 12 | | RG_light_grad_10_3 / _8 / _17 | 5 / 1 / 0 | 8 / 2 / 0 |
| DF_light_grad_40_3 | **266** | 18 | | RG_light_grad_40_3 / _8 / _17 | 18 / 12 / 4 | 20 / 16 / 10 |
| DF_light_grad_100_3 | 4 | 6 | | RG_light_grad_100_3 / _8 / _17 | 4 / 10 / 12 | 4 / 8 / 12 |
| DF_light_iso_8 | 65 | 3 | | RG_dense_grad_10 / 40 / 100_3 | 7 / 22 / 4 | 6 / 21 / 2 |
| DH_light_iso_3 | 0 | 0 | | FC_light_iso_3 | 0 | 0 |

- **Only fresh DF snow really compacts:** the top sinks much more than the bottom.
- **All aged snow (RG, FC, DH) is essentially rigid.** Where it moves at all (≤ 22 voxels), top and bottom move
  together, so the whole sample shifts rather than compacting.
- Within DF, colder snow settles less (−8 °C: 65 vs −3 °C: 144). DF at 100 K/m barely settles yet changes fastest.

**Training** (`outputs/stage4/{diffusion,unet}_holdout-8/train_log.csv`): 16 experiments, 41,680 train pairs and
10,420 val pairs.

| model | steps | time | validation loss (EMA) | note |
|---|---|---|---|---|
| conditional U-Net | 10,000 | 63 min | BCE 0.208 → **0.166** | still improving at the end |
| conditional diffusion | 30,000 | 126 min | v-MSE 0.366 → **0.0247** | still improving slowly |

The two runs shared the GPU for the first 63 min (about 6.3 min per 1,000 steps each). Alone, the diffusion
model ran at about 3.2 min per 1,000 steps.

**Demo: does the model listen to the conditions?** (`03_demo.py`, `outputs/stage4/demo_conditions.png`)
- Setup: the same 20 real DF cubes from DF_light_iso_3 at 0 h. For each requested condition, the mean surface
  per ice voxel (∝ SSA) of the generated futures, starting at 0.490:

  | requested condition | 4 h | 12 h | 24 h | 48 h | 96 h |
  |---|---|---|---|---|---|
  | −3 °C, 0 K/m | 0.480 | 0.470 | 0.438 | 0.392 | 0.361 |
  | −17 °C, 0 K/m | 0.489 | 0.488 | 0.484 | 0.459 | 0.417 |
  | −3 °C, 100 K/m | 0.407 | 0.373 | 0.310 | 0.308 | 0.278 |
  | −17 °C, 100 K/m | 0.490 | 0.463 | 0.400 | 0.322 | **0.261** |
- ✓ **Longer Δt → less surface**, steadily.
- ✓ **Gradient:** 100 K/m transforms much faster than 0 K/m, as in the real data (§7.4).
- ✓ **Temperature without a gradient:** −17 °C transforms clearly less than −3 °C. The model *never saw DF snow at
  −17 °C*, so it transferred the temperature effect from RG snow to DF snow.
- ✗ **The combination −17 °C + 100 K/m is wrong.** It starts slowly, as cold snow should, but by 96 h it predicts
  *more* change than −3 °C + 100 K/m. Real data says the opposite: RG at 100 K/m loses 31% of its SSA at −3 °C
  but 8% at −17 °C.
  - Fresh snow + very cold + strong gradient never occurs in training, and the model combines the two effects
    wrongly at long horizons.
  - **Lesson:** a conditional model interpolates individual factors well, but can fail on *unseen combinations*
    of them.

**Several futures of one input** (`demo_samples.png`, −3 °C, 10 K/m, +96 h):
- The 4 samples differ a lot. Some keep the input's grains; others are almost unrelated (a single new blob, or
  an empty cube).
- At long horizons the model is very uncertain, and it sometimes leans on "what snow generally looks like" more
  than on *this* snow. That's partly honest uncertainty (the real 48 h tracked IoU is only 0.20), but it
  suggests the input is under-used at long Δt. Stage 5 measures this against the real futures.

### 10.7 Improving Stage 4: an automated loop (`run_improve.sh`, tmux window `improve`)
**Weaknesses found in §10.6:**
1. The input is under-used at long horizons: some 96 h samples are unrelated to the input, or empty.
2. Unseen combinations of conditions are handled wrongly (cold + strong gradient).
3. Ice is under-generated (inherited from Stage 3).
4. It's under-trained: the validation loss was still falling.

**Changes tested** (`snowlib/conditional.py`, `snowlib/models.py`, `02_train.py` flags):

| change | flag | targets weakness | idea |
|---|---|---|---|
| FiLM / adaptive GroupNorm | `--film` | 1, 2 | conditions *scale and shift* the normalised features in every block (multiplicative), instead of being added |
| physics-informed condition features | `--cond_v 2` | 2 | adds the Arrhenius rate factor exp(−6849(1/T − 1/270 K)), log Δt, and a "condition present" flag |
| classifier-free guidance | `--cfg_drop 0.15`, sample with `guidance` w | 1 | the snow-now channel and conditions are hidden in 15% of training samples; sampling uses v = v_uncond + w·(v_cond − v_uncond), and w > 1 pulls samples towards *this* snow under *these* conditions |
| long-horizon oversampling | `--oversample_long` | 1 | horizon k sampled with weight ∝ √k |
| wider network, longer training | `--ch 48,96,192,256 --steps 50000` | 4 | round 2 only |

**How "better" is decided** (`05_score.py` + `06_select.py`). Only the validation side of the 16 *training*
experiments is used; the −8 °C test set is never looked at.

**A. Accuracy:** 96 cubes (16 experiments × Δt 4 / 24 / 96 h × 2), full 1,000-step sampler.
- `iou_gain` = IoU(sample, truth) − IoU(copy, truth)
- `ssa_err` = |surface ratio − 1|
- `ice_frac_err`
- **composite** = iou_gain − ssa_err − ice_frac_err

**B. Physics consistency:** the demo test on DF and RG first-scan cubes at 0 and 100 K/m. −17 °C must keep more
surface than −3 °C, which gives 4 checks; v1 fails DF at 100 K/m.

**A candidate counts as better than v1 (C0) only if all three hold:**
- its composite is at least 0.005 higher
- at least as many consistency checks pass
- its 96 h iou_gain is no worse

**Loop:**

| step | what | result |
|---|---|---|
| 0 | wait for the v1 Stage 5 run, archive it to `outputs/stage5/v1_models/` | |
| 1 | train in parallel: **C1** (FiLM + v2 features + CFG, 30k steps), **C3** (C1 + long-horizon oversampling), **U-Net v2** (FiLM + v2 features); score C0 | |
| 2 | score C1 and C3 at guidance w = 1 and 2, then select | **stop if better** |
| 3 | otherwise **C2** = the better round-1 recipe + wider network + 50k steps, then score and select | |
| 4 | Stage 5 with the selected diffusion model, guidance and U-Net (`best.json`), using 2 samples per held-out cube | |

The U-Net is selected by its own validation BCE.

**Results** (validation only; `outputs/stage4/improve/*/score.json`, decision in `best.json`):

| candidate | composite ↑ | iou_gain ↑ | iou_gain 96 h | SSA err ↓ | ice err ↓ | change recall | consistency |
|---|---|---|---|---|---|---|---|
| **C3, w = 2 (selected)** | **−0.113** | **+0.023** | **+0.031** | 0.105 | **0.030** | 0.35 | **4/4** |
| C0 = v1 baseline | −0.135 | −0.007 | +0.006 | **0.096** | 0.031 | 0.41 | 2/4 |
| C3, w = 1 | −0.150 | −0.005 | +0.002 | 0.113 | 0.032 | 0.42 | 3/4 |
| C1, w = 1 | −0.159 | −0.011 | −0.008 | 0.113 | 0.036 | **0.43** | 4/4 |
| C1, w = 1.5 (extra) | −0.162 | +0.010 | +0.012 | 0.135 | 0.036 | 0.39 | 3/4 |
| C1, w = 2 | −0.154 | +0.010 | +0.006 | 0.130 | 0.033 | 0.36 | 2/4 |

Here C1 = FiLM + v2 features + CFG training, and C3 = C1 + long-horizon oversampling. Both were trained for
30k steps and reached a validation v-MSE of 0.0232 / 0.0234, against 0.0247 for v1.

- **Round 1 found a better model,** so the loop stopped and round 2 wasn't needed.
- **Selected: C3 sampled with guidance w = 2.** It passes all three criteria:
  - its composite is +0.022 above C0
  - it passes 4/4 physics checks against 2/4
  - its 96 h IoU gain is +0.031 against +0.006
- **The input under-use problem is largely fixed.** C3 now beats copying the input, increasingly so at longer
  horizons (IoU gain +0.010 / +0.026 / +0.031 at 4 / 24 / 96 h).
- **Physics consistency is fixed.** DF at 100 K/m now gives 0.379 at −17 °C against 0.275 at −3 °C, the correct
  order with a wide margin (v1 had it reversed).
- **Guidance is a dial between "follow the input" and "dare to change":**
  - higher w gives better IoU and lower change recall (0.42 → 0.35 for C3)
  - with C1, w > 1 also hurt SSA and consistency
- **Not fixed:** the SSA error at 96 h (0.208 vs v1's 0.148). Long-horizon structure stays the weakest point.
- **Caveat:** these margins are modest, and each horizon has 32 cubes. Stage 5 on the unseen −8 °C runs is the
  real test.
- **U-Net:** v2 (FiLM + v2 features) reaches a validation BCE of **0.1616**, against 0.1658 for v1 at the same
  10k steps, so v2 is used in Stage 5.

### 10.8 Improvement round 2 (`run_improve2.sh`, tmux session `snow2`)
Same rules as round 1: everything is judged on **validation only** (`05_score.py`). A candidate must beat the
current best, **C3 @ w = 2** (composite −0.113), on all three counts: composite ≥ base + 0.005, consistency ≥ base,
and 96 h IoU gain ≥ base (`06_select.py`). The rules were fixed before any run.

| # | idea | how |
|---|---|---|
| 2 | per-horizon guidance | `08_tune_guidance.py` tunes w separately for each Δt → schedule `{4h: 2, 12h: 2, 24h: 3, 48h: 2, 96h: 1}` |
| 3 | longer training | C4 = C3 warm-started for +30k steps (`diffusion_v2_long60k`, val loss 0.0218) |
| 1 | wider context | C5 = C4's parent + a 128³ neighbourhood channel (2× downsampled, `07_add_context.py`), +30k steps (`diffusion_v2_ctx`, val loss 0.0219) |

**Validation table (sorted by composite):**

| candidate | guidance | composite ↑ | IoU gain | 96 h IoU gain | SSA err | change recall | consistency |
|---|---|---|---|---|---|---|---|
| C4 | schedule | **−0.100** | +0.025 | +0.027 ✗ | **0.094** | 0.39 | 4/4 |
| C5 | schedule | −0.111 | +0.023 | +0.021 | 0.102 | 0.39 | 4/4 |
| **C3 (base)** | 2 | −0.113 | +0.023 | +0.031 | 0.105 | 0.35 | 4/4 |
| C4 | 2 | −0.118 | +0.030 | **+0.050** | 0.115 | 0.38 | 4/4 |
| C3 | schedule | −0.124 | +0.016 | +0.012 | 0.108 | 0.37 | 3/4 |
| C3 | 1 | −0.150 | −0.005 | +0.002 | 0.113 | 0.42 | 3/4 |
| C5 | 2 | −0.152 | +0.029 | +0.045 | 0.148 | 0.39 | 2/4 |

**Decision: no candidate passed, so Stage 5 keeps C3 @ w = 2.**
- **Near miss:** C4 with the schedule has the best composite (+0.012 over base) and SSA error, but its 96 h IoU gain
  (0.027) is below the base's (0.031). The pre-set rule rejects it. Changing the rule after seeing the numbers
  would be tuning on the result, so it was not changed.
- **Longer training helps a little.** C4 beats C3 at both w = 2 and with the schedule, on IoU gain and change recall.
- **The schedule alone does not help C3** (−0.124). It only paid off on top of the longer-trained C4.
- **Wider context gave no benefit** (C5 ≤ C4 everywhere, and at w = 2 it breaks two consistency checks). The 64³
  cube with a coarse 128³ halo does not hold the information the model is missing.
- These differences are small (96 cubes in total), so they are within noise of each other.

### 10.9 Warm start from Stage 3 v2 (`outputs/stage4/diffusion_v2_s3init`, `outputs/stage4/improve3/`)
**Idea:** start the conditional model from the unconditional Stage 3 v2 weights (§9.8), which already know what
snow looks like, instead of from random weights. Then Stage 4 only has to learn *how snow changes*.
```bash
python stage4_conditional/02_train.py --kind diffusion --film --cond_v 2 --cfg_drop 0.15 --oversample_long \
       --holdout -8 --init_from outputs/stage3/ddpm_v2_all/last.pt --steps 30000 --run_name diffusion_v2_s3init
python stage4_conditional/05_score.py --run outputs/stage4/diffusion_v2_s3init --guidance 2 --out outputs/stage4/improve3/S
python stage4_conditional/06_select.py --dir outputs/stage4/improve3 --baseline C3:2.0
```
- **How the weights are transferred** (`02_train.py --init_from`):
  - Every layer with the same shape is copied (from the parent's EMA weights).
  - The first convolution gets a new input channel (the snow-now cube); its new weights start at 0.
  - The condition branch (`c_mlp`) doesn't exist in the parent. Its last layer is set to 0, so **at step 0 the model
    is exactly the Stage 3 model** and the conditions are learned from there.
- **Same recipe as C3** otherwise (FiLM, v2 conditions, CFG drop 0.15, long-Δt oversampling, 30k steps, 41,680 pairs).

**Result** (same validation cubes and scorer as §10.7; guidance w = 2):

| candidate | composite ↑ | IoU gain | 96 h IoU gain | SSA err ↓ | change recall | consistency |
|---|---|---|---|---|---|---|
| **C3** (`diffusion_v2_long`, current best) | **−0.113** | 0.023 | 0.031 | **0.105** | 0.349 | 4/4 |
| S (`diffusion_v2_s3init`) | −0.138 | **0.026** | **0.039** | 0.132 | **0.395** | 4/4 |

- **The warm start learns change better:** higher IoU gain (largest at 96 h) and 13% more of the truly changed
  voxels recovered.
- **But its surfaces are less realistic,** especially far ahead: SSA error 0.302 at 96 h. The composite score
  weighs SSA, so **C3 stays the selected model** (`06_select.py` exit 1 = "not better").
- A plausible reason: the Stage 3 v2 prior itself makes too-fragmented ice (§9.8), and the warm-started model
  inherits it, which inflates the surface.

### 10.10 Physics-guided diffusion, trained on all 24 horizons (`run_physics_allk.sh`, `outputs/stage4/diffusion_v2_phys_allk`)
**Idea (the research novelty):** don't make the network learn snow physics from scratch. Give it the **physics
prediction as an extra input channel**:
- The physics channel is the calibrated coarsening model of §11.3: blur + volume-preserving threshold,
  σ = √(2·D·Δt), with D fitted on the training experiments only.
- So the network sees (noisy future, snow now, **physics forecast**) and only has to learn the **correction** to physics.
- Because physics is a smooth function of temperature, gradient and Δt, it could help most where the network
  has no data, such as the unseen −8 °C.

**How it is built**
- `snowlib/physics.py: physics_cube(x, c3, coef)`. It turns the condition vector back into T, gradient and Δt and
  returns the physics forecast. It is identical to the Stage 5 physics predictor.
- `02_train.py --physics_cal outputs/stage5/physics_calibration.json`:
  - Stores the coefficients in the checkpoint args.
  - Refuses a calibration made with a different held-out split.
  - `CondPairs` computes the physics channel **after** augmentation, so it always matches the flipped cube.
- `CondDiffusion.sample()` computes the channel itself, so scoring and Stage 5 need no changes.
- Classifier-free guidance: the "no condition" branch zeroes this channel too.
- **All horizons:**
  - `01_make_pairs.py --all_k --out_dir pairs_allk` builds pairs for every k = 1 … 24 scans (4 … 96 h) instead of
    the 5 used so far.
  - It reuses the saved alignment, so tracking is identical.
  - Result: 179,856 train / 44,964 val pairs (14 GB, gitignored), from the 16 training experiments of the −8 °C split.
  - Checked: Δt in the condition matches k, the train/val x ranges are unchanged, tracking matches the alignment,
    and ice fraction is 0.104 as before.
  - The share of voxels that change rises 2.8% → 14.8% → 19.6% at 4 / 24 / 96 h.
- **Everything else = C3:** FiLM, cond v2, CFG drop 0.15, √k long-horizon oversampling, 30k steps.
- **Scoring and Stage 5 still use the original 5-horizon cubes,** so the numbers compare directly with C3.
- A first run on the 5 original horizons only (`run_physics.sh`) was stopped at 16k steps by choice, to switch to
  all horizons. It was tracking C3's validation loss ~1% behind. Its checkpoint is kept in
  `outputs/stage4/diffusion_v2_phys_5h_stopped16k/`.

```bash
bash run_physics_allk.sh      # pairs (~10 min, 2 parallel streams) -> train (103 min) -> score -> select -> Stage 5 (2.6 h)
```
Validation loss: 0.391 (1k steps) → 0.040 (5k) → 0.035 (10k) → 0.030 (20k) → **0.029 (30k)**. This is not
comparable to C3's 0.023, because it is averaged over all 24 horizons.

**Selection result** (same validation cubes and scorer as §10.7, `outputs/stage4/improve4/`):

| candidate | w | composite ↑ | IoU gain | 96 h IoU gain | SSA err ↓ | ice err ↓ | change recall | consistency |
|---|---|---|---|---|---|---|---|---|
| **C3** (current best) | 2 | **−0.113** | **+0.023** | **+0.031** | **0.105** | **0.030** | 0.35 | **4/4** |
| PA (physics, all horizons) | 2 | −0.162 | +0.016 | +0.027 | 0.143 | 0.035 | **0.40** | 3/4 |
| PA | 1 | −0.161 | −0.016 | 0.000 | 0.111 | — | 0.45 | 4/4 |

- **Not better than C3:** `06_select.py` exit 1. **C3 stays the selected model.**
- **PA recovers more of the real change** (recall 0.40 vs 0.35), but its IoU gain is lower and its surfaces are less
  realistic, especially at 96 h (SSA err 0.31 vs 0.21).
- **One consistency check fails:** for RG_light_grad_10_3 at 100 K/m, PA predicts more change at −17 °C than at
  −3 °C.
- **Two changes are confounded** here: the physics channel **and** the all-horizon training set.
  - With √k oversampling over 24 horizons, 4 h pairs are only ~2% of the draws.
  - So the 5 tested horizons get much less practice than in C3.
  - The clean test of the physics channel alone is the 5-horizon run (`run_physics.sh`) taken to 30k steps (§14).

### 10.11 Physics channel alone (`run_physics.sh`, `outputs/stage4/diffusion_v2_phys`)
**Why:** §10.10 changed two things at once (physics channel + all 24 horizons). With the same 30k steps × batch 16,
the 5 tested horizons got only **18%** of PA's training draws (C3: 100%), about 5.5× less practice. So this run
keeps C3's exact data (41,680 train / 10,420 val pairs, 5 horizons) and adds only the physics channel.
```bash
bash run_physics.sh      # train (104 min) -> score (51 min) -> select -> Stage 5 (2.6 h)
```
- **Validation loss: 0.0234 at 30k, the same as C3 (0.0234).** Directly comparable this time (same pairs).

| candidate | w | composite ↑ | IoU gain | 96 h IoU gain | SSA err ↓ | ice err ↓ | change recall | consistency |
|---|---|---|---|---|---|---|---|---|
| **C3** (current best) | 2 | **−0.113** | 0.023 | **0.031** | 0.105 | **0.030** | 0.35 | 4/4 |
| **P (physics only)** | 2 | −0.115 | 0.023 | 0.030 | **0.102** | 0.036 | **0.36** | 4/4 |
| P | 1 | −0.136 | 0.000 | 0.022 | 0.103 | 0.033 | 0.44 | 4/4 |
| PA (physics, all horizons, §10.10) | 2 | −0.162 | 0.016 | 0.027 | 0.143 | 0.035 | 0.39 | 3/4 |

- **P ties C3:** composite −0.115 vs −0.113. Equal IoU gain, slightly better SSA and recall, slightly worse ice amount.
  `06_select.py` exit 1 (not strictly better), so **C3 stays the selected model**.
- **So the physics channel is neutral, and PA's drop came from the all-horizon training set** (the tested horizons
  were under-trained), not from the physics input.

---

## 11. Stage 5: Research experiments

**Goal:** hold out an entire environmental condition, predict its future structures, compare the predictions
with the real scans, and compare diffusion against the baseline and a physics model.

### 11.1 Scripts
```bash
python stage5_research/01_calibrate_physics.py --holdout -8   # physics baseline, training experiments only
python stage5_research/02_evaluate.py          --holdout -8   # all predictors (~30 min)
```

### 11.2 Design
- **Held out: all −8 °C experiments** (DF_light_iso_8 and RG_light_grad_{10,40,100}_8).
  - Training has −3 °C and −17 °C only, so this tests **interpolation in temperature**.
  - Every held-out gradient (0, 10, 40, 100 K/m) does appear in training, at other temperatures.
- **Predictors:**

  | predictor | description |
  |---|---|
  | copy | the future = the present |
  | physics | curvature-driven coarsening (below) |
  | U-Net | conditional U-Net, one deterministic answer (> 0.5) |
  | diffusion | conditional DDPM, 1 sample for the scores; 4 samples per held-out cube to see the uncertainty |
- **Test sets:**
  - **held-out:** −8 °C cubes from every start time, plus all cubes starting at t = 0.
  - **in-distribution:** the val side of the training experiments. Comparing the two measures the generalisation gap.
- **Metrics per cube, vs Δt:** ice IoU, change recall, ice-fraction error, SSA ratio.
- **SSA trajectory:** from the first scan only, predict 4–96 h ahead and compare the predicted surface decay
  curve with the real one. This is the physically most meaningful test.

### 11.3 The physics baseline (`snowlib/physics.py`)
- **Idea:** in isothermal metamorphism, interfaces move to reduce curvature while the ice volume is conserved.
  The simplest numerical version is:
  1. Blur the ice indicator with a Gaussian of width σ.
  2. Threshold at the quantile that keeps the ice fraction unchanged.
  3. Diffusion-like smoothing for a time Δt gives σ² = 2·D·Δt.
- **Rate:** an Arrhenius law, `ln D = a − b/T + c·grad`, because vapour pressure, and so the exchange rate,
  grows roughly exponentially with temperature.
- **Calibration** (`01_calibrate_physics.py`, training experiments only):
  1. For each experiment and Δt, find the σ whose prediction matches the real future's surface per ice voxel
     (24 cubes, interpolated over a σ grid).
  2. Fit D per experiment, then fit (a, b, c) across experiments.
- **Smoke test** on 1 experiment: the σ needed grows from 0.9 (4 h) to 4.9 (96 h), so roughly diffusive as assumed.
- **Full calibration** (16 training experiments):
  - With temperature and gradient only, the fit is `ln D = 25.4 − 7706/T − 0.0115·grad`, with an rms error in
    ln D of 1.18 (about 3×).
  - The temperature term is physically sensible: 7,706 K is of the order of the sublimation enthalpy of ice
    (about 51 kJ/mol, i.e. about 6,100 K).
  - Adding the **starting snow's detail s0** (its surface per ice voxel), `ln D = 26.8 − 6849/T − 0.0149·grad
    + 3.07·ln s0`, cuts the error to **0.86**. Detailed snow coarsens much faster, roughly D ∝ s0³.
  - **This version is used in Stage 5,** with s0 taken from each input cube. The learned models see the input
    structure, so the physics baseline gets the same information.
  - **Gradient experiments fit badly** (σ² not growing steadily with Δt), as expected from finding 4 in §7.4.
  - Outputs: `outputs/stage5/physics_calibration.{json,png}`.
- **Limits (stated honestly):**
  - It ignores the real effect of the gradient: vapour flux along z, faceting, depth hoar and upward ice transport.
  - It ignores the settling.
  - So it is a physics-*inspired* baseline. A true simulation, solving vapour diffusion and heat transport in
    the pore space, is beyond this project.

### 11.4 Findings: v1 models (`outputs/stage5/v1_models/`)
Held out: the 4 experiments at −8 °C, never seen in training. That's 720 cubes: all t = 0 cubes plus 16 random
start times per (experiment, Δt). The diffusion score uses 1 of 4 samples.

| method | ice IoU ↑ | change recall ↑ | ice-fraction error ↓ | SSA ratio (1 = right) | SSA error ↓ |
|---|---|---|---|---|---|
| copy | 0.607 | 0.00 | 0.025 | 1.054 | 0.092 |
| physics | 0.601 | 0.11 | 0.025 | 0.974 | 0.101 |
| U-Net | **0.623** | **0.50** | 0.052 | 1.064 | 0.155 |
| diffusion | 0.592 | 0.44 | 0.029 | **1.017** | **0.078** |

**SSA ratio by horizon** (held-out):

| Δt | 4 h | 12 h | 24 h | 48 h | 96 h |
|---|---|---|---|---|---|
| copy | 1.00 | 1.01 | 1.03 | 1.06 | 1.17 |
| physics | 0.99 | 0.97 | 0.97 | 0.95 | 0.99 |
| U-Net | 0.95 | 0.95 | 0.98 | 1.15 | **1.36** |
| diffusion | 1.00 | 1.00 | 1.02 | 1.01 | **1.06** |

The ice-fraction error at 96 h is: copy 0.052, physics 0.052, U-Net **0.128**, diffusion 0.062.

**Interpretation**
- **The U-Net wins the voxel-matching scores** (IoU 0.62, change recall 0.50). It predicts the *average* future,
  and IoU-type scores reward averages.
- **But the U-Net is physically wrong at long horizons:** SSA is 36% off at 96 h, and its ice-fraction error is
  2–2.5× the others'.
- **Diffusion produces the most realistic snow:** the best SSA at every horizon, and an ice amount close to the
  truth. It pays with slightly lower IoU, because it commits to *one* sharp, plausible future instead of the
  blurry mean. This is the **perception–distortion trade-off** between deterministic and generative predictors.
- **The physics baseline** keeps SSA in range by construction (it's calibrated on SSA) but recovers few of the
  actually changed voxels (0.11). It isn't a voxel-level predictor.
- **Temperature interpolation works.** Held-out scores are as good as in-distribution scores (diffusion SSA error:
  0.078 held-out, 0.107 in-dist), so −8 °C, between the trained −3 and −17 °C, is handled fine.
- Figures: `metrics_vs_dt.png`, `ssa_trajectories.png`, `examples_<exp>.png`.

### 11.5 Findings: improved models (`outputs/stage5/v2_models/`)
**Models used:** diffusion = C3 (`diffusion_v2_long`) with guidance w = 2, 2 samples per held-out cube; U-Net = v2.
The held-out set has 640 cubes: all t = 0 cubes plus 12 random start times per (experiment, Δt). It differs
slightly from v1's 720, so the copy scores move by about 0.004.

**Held-out (−8 °C), before → after:**

| method | ice IoU ↑ | change recall ↑ | ice-frac error ↓ | SSA ratio | SSA error ↓ |
|---|---|---|---|---|---|
| copy | 0.607 → 0.603 | 0 | 0.025 → 0.026 | 1.05 | 0.092 → 0.094 |
| physics | 0.601 → 0.596 | 0.11 | 0.025 → 0.026 | 0.97 | 0.101 → 0.105 |
| U-Net | 0.623 → **0.629** | **0.50** → **0.50** | 0.052 → 0.051 | 1.06 → 1.13 | 0.155 → 0.207 ✗ |
| **diffusion** | 0.592 → **0.626** ✓ | 0.44 → 0.40 | 0.029 → 0.029 | 1.02 → 1.04 | **0.078 → 0.082** |

**Held-out by horizon** (improved models):

| Δt | IoU copy / diffusion / U-Net | SSA ratio diffusion / U-Net | ice-frac error diffusion / U-Net |
|---|---|---|---|
| 4 h | 0.887 / **0.893** / **0.895** | 1.01 / 0.96 | 0.003 / 0.004 |
| 12 h | 0.746 / 0.780 / **0.798** | 1.01 / 0.96 | 0.010 / 0.013 |
| 24 h | 0.592 / 0.635 / **0.664** | 1.03 / 0.99 | 0.020 / 0.034 |
| 48 h | 0.464 / **0.483** / **0.483** | **1.05** / 1.29 | **0.043** / 0.080 |
| 96 h | 0.329 / **0.341** / 0.306 | **1.08** / 1.53 | **0.068** / 0.125 |

**Conclusions**
1. **The improvements transfer to the unseen −8 °C test.** The diffusion IoU rose from 0.592 to **0.626**:
   - it now **beats copying** at every horizon
   - it **ties the U-Net** overall (0.626 vs 0.629)
   - it is the **best of all methods at 96 h** (0.341 vs U-Net 0.306 and copy 0.329)
2. **Diffusion keeps its realism.** It has the lowest SSA error of the learned models (0.082 vs U-Net 0.207) and
   an ice amount close to the truth. In `ssa_trajectories.png`, the diffusion predictions (green) follow the real
   SSA curve of all four −8 °C experiments, predicted only from their first scan.
3. **The U-Net degrades at long horizons.** Its 96 h SSA ratio is 1.53 and its ice-fraction error is twice
   diffusion's. On RG_light_grad_100_8 its predicted surface explodes (×5). A lower BCE (v2) made it *more
   confident, not more physical*: the SSA error rose from 0.155 to 0.207.
4. **The price of guidance:** diffusion recovers fewer of the truly changed voxels (0.44 → 0.40). The U-Net still
   leads that metric (0.50).
5. **Physics baseline:** good for RG snow, but far too fast for DF_light_iso_8. It over-coarsens: the Arrhenius
   law fitted mostly on RG/DF at −3 °C overestimates the rate at −8 °C for fresh snow.
6. **Generalisation gap ≈ 0.** Held-out and in-distribution scores are similar for every method (diffusion IoU
   0.626 held-out vs 0.619 in-dist), so interpolating to an unseen temperature works.

**Overall:** the improved conditional diffusion model is the best all-round predictor of snow metamorphism here.
It matches the deterministic U-Net on voxel accuracy, beats it at long horizons, and is the only learned model
whose predicted snow stays physically realistic (SSA, ice amount) up to 96 h on unseen conditions.

**Remaining limits:**
- Single 64³ cubes (0.54 mm) give limited context.
- It's weaker on unseen *combinations* of conditions (§10.6), though guidance training fixed the tested cases.
- It still recovers only about 40% of the truly changed voxels.
- Each result is a single run, with no repeated seeds.

---

### 11.6 Final Stage 5: with ensemble forecasts (`outputs/stage5/`; previous run in `v2_models/`)
**Models:** the same as §11.5 (round 2 kept C3 @ w = 2; U-Net v2). New: **4 diffusion samples per held-out cube**.
- `diffusion` = the first sample (a single forecast, as before)
- `diffusion_ens` = majority vote of the 4 samples (ice if > 2 of 4 say ice)
- the share of samples saying "ice" is used as a **probability**, compared with the U-Net's probability via the
  Brier score and a reliability curve (`calibration.png`, `calibration.json`)

The held-out set is 560 cubes (all t = 0 cubes + 8 random start times per (experiment, Δt)). The ensemble is
held-out only, so its in-distribution row is empty.

**Held-out (−8 °C):**

| method | ice IoU ↑ | change recall ↑ | ice-frac error ↓ | SSA ratio | SSA error ↓ |
|---|---|---|---|---|---|
| copy | 0.607 | 0 | 0.024 | 1.06 | 0.095 |
| physics | 0.598 | 0.11 | 0.024 | 0.97 | 0.106 |
| U-Net | **0.633** | **0.50** | 0.053 | 1.10 | 0.173 |
| **diffusion** (1 sample) | 0.630 | 0.41 | **0.027** | **1.04** | **0.081** |
| diffusion ensemble (4) | 0.632 | 0.40 | 0.043 | 1.23 | 0.236 |

**IoU by horizon:**

| Δt | copy | physics | U-Net | diffusion | diffusion ens |
|---|---|---|---|---|---|
| 4 h | 0.889 | 0.879 | 0.896 | 0.898 | **0.908** |
| 12 h | 0.749 | 0.736 | **0.803** | 0.786 | 0.800 |
| 24 h | 0.603 | 0.591 | **0.674** | 0.645 | 0.655 |
| 48 h | 0.471 | 0.459 | **0.493** | 0.482 | 0.486 |
| 96 h | 0.323 | 0.325 | 0.298 | **0.337** | 0.310 |

**SSA ratio at 96 h:** diffusion 1.09, U-Net 1.54, ensemble 1.70, physics 0.99 (truth = 1).

**Probability quality:** Brier score U-Net **0.067**, diffusion ensemble 0.085. The ensemble's reliability
(predicted share → observed ice): 0/4 → 0.05, 1/4 → 0.28, 2/4 → 0.39, 3/4 → 0.53, 4/4 → 0.91. It is roughly
calibrated but over-confident at 3/4, and 4 samples only give 5 probability levels.

**Conclusions**
1. **§11.5 is reproduced** on a new random set of cubes. Single-sample diffusion: IoU 0.630 (U-Net 0.633, a tie),
   best of all at 96 h, and the lowest SSA error (0.081 vs 0.173) and ice error of the learned models.
2. **Majority voting sharpens accuracy but destroys realism.** The vote raises IoU a little at short horizons
   (4 h: 0.908, the best), but it averages away thin ice features, so it loses ice (error 0.027 → 0.043) and makes
   the surface too large (SSA ratio 1.70 at 96 h). The same effect makes the U-Net unrealistic. **For realistic
   snow, use individual samples, not their average.**
3. **The U-Net gives better probabilities** (Brier 0.067 vs 0.085). Four samples are too few for a smooth
   probability; more samples would help but cost about 1.5 h per extra sample here.
4. **No change to the overall verdict:** the diffusion model ties the U-Net on voxel accuracy, wins at 96 h, and is
   the only learned model whose snow stays physically realistic.

### 11.7 A second held-out split: gradient 40 K/m (`outputs/stage5_grad40/`)
**Why:** −8 °C tests one unseen *temperature*. A result holds up better if it survives a different unseen condition.
Held-out splits are now written as short specs (`snowlib/splits.py`): `-8`, `grad:40`, `type:FC`.
```bash
python stage5_research/01_calibrate_physics.py --holdout grad:40 --out outputs/stage5_grad40
python stage4_conditional/02_train.py --kind unet --film --cond_v 2 --holdout grad:40 --run_name unet_v2_grad40
python stage4_conditional/02_train.py --kind diffusion --film --cond_v 2 --cfg_drop 0.15 --oversample_long \
       --holdout grad:40 --steps 30000 --run_name diffusion_v2_grad40
python stage5_research/02_evaluate.py --holdout grad:40 --diffusion_run outputs/stage4/diffusion_v2_grad40 \
       --unet_run outputs/stage4/unet_v2_grad40 --guidance 2 --n_ens 1 --per_k_heldout 8 \
       --physics outputs/stage5_grad40/physics_calibration.json --out outputs/stage5_grad40
```
- **Held out: all 5 experiments at 40 K/m** (DF_light_grad_40_3, RG_dense_grad_40_3, RG_light_grad_40_{3,8,17}).
  Training keeps 0, 10 and 100 K/m, so this tests **interpolation in gradient**. Every held-out temperature and snow
  type does appear in training.
- **All three learned/fitted predictors were redone without the 40 K/m runs** (physics calibration, U-Net,
  diffusion; C3 recipe, w = 2). 39,056 train pairs.
- **Test set:** 700 held-out cubes (140 per Δt); in-distribution = 450 val cubes (30 from each of the 15 training experiments).

**Held-out (40 K/m):**

| method | ice IoU ↑ | change recall ↑ | ice-frac error ↓ | SSA ratio | SSA error ↓ |
|---|---|---|---|---|---|
| copy | 0.540 | 0 | 0.027 | 1.08 | 0.132 |
| physics | 0.541 | 0.02 | 0.027 | 1.02 | **0.090** |
| U-Net | 0.560 | **0.42** | 0.050 | 1.18 | 0.250 |
| **diffusion** | **0.571** | 0.32 | 0.029 | 1.03 | 0.106 |

**IoU (SSA ratio) by horizon:**

| Δt | copy | physics | U-Net | diffusion |
|---|---|---|---|---|
| 4 h | 0.860 (1.01) | 0.860 (1.01) | **0.881** (0.99) | 0.866 (1.00) |
| 12 h | 0.698 (1.02) | 0.699 (1.00) | **0.727** (1.02) | **0.727** (0.99) |
| 24 h | 0.537 (1.06) | 0.539 (1.02) | 0.570 (1.14) | **0.582** (1.00) |
| 48 h | 0.373 (1.13) | 0.373 (1.05) | 0.410 (1.27) | **0.419** (1.06) |
| 96 h | 0.234 (1.20) | 0.234 (1.05) | 0.214 (1.61) | **0.264** (1.08) |

**Per held-out experiment (IoU):** diffusion is best or tied on DF_light_grad_40_3 (0.295; the U-Net drops below
copying here, 0.253), RG_light_grad_40_3 (0.573) and RG_light_grad_40_8 (0.625); the U-Net is slightly ahead on
RG_dense_grad_40_3 (0.606 vs 0.600) and RG_light_grad_40_17 (0.771 vs 0.763).

**Conclusions**
1. **The −8 °C verdict reproduces on an unseen gradient.** Diffusion has the best overall IoU, the gap grows with
   Δt, and at 96 h it is the only learned model clearly above copying (U-Net falls below it).
2. **Diffusion stays realistic:** SSA ratio 1.00–1.08 at every horizon, against 1.14–1.61 for the U-Net.
3. **The U-Net still recovers more changed voxels** (0.42 vs 0.32) and wins at 4 h, as at −8 °C.
4. **The generalisation gap is small:** diffusion IoU 0.645 in-distribution vs 0.571 held-out, about the same drop
   as copying (0.628 → 0.540), so most of the gap is the held-out snow simply changing more, not the model failing.
5. **Physics** remains the most realistic surface predictor (SSA error 0.090) but adds almost nothing to IoU.

**Caveats**
- **This split's training includes −8 °C data on purpose.** The 40 K/m models keep DF_light_iso_8,
  RG_light_grad_10_8 and RG_light_grad_100_8 (only RG_light_grad_40_8 is held out), because this test is about an
  unseen *gradient*. They are separate models trained from scratch; the −8 °C results (§11.4–11.6, §11.8) use
  models that never saw any −8 °C data.
- **Mild selection leak.** The recipe (C3) and guidance w = 2 were picked in the improvement rounds (§10.7–10.8) on
  validation cubes of the −8 °C split's 16 training experiments. Those include four of the five 40 K/m experiments
  (DF_light_grad_40_3, RG_dense_grad_40_3, RG_light_grad_40_3, RG_light_grad_40_17). So the *settings* were tuned
  while seeing some 40 K/m snow, although the 40 K/m models themselves never trained on it. Guidance and recipe are
  coarse choices, so the effect is probably small, but this result is slightly less clean than the −8 °C one. A fully
  clean version would re-run the selection with the 40 K/m experiments excluded.

### 11.8 Autoregressive rollout vs direct prediction (`03_rollout.py`, `outputs/stage5/rollout/`)
```bash
python stage5_research/03_rollout.py --per_exp 12     # ~3-4 h, full 1000-step sampler
```
- **direct:** one call with Δt = 96 h (what Stages 4–5 do).
- **rollout:** 4 h steps chained, each fed the previous *prediction*, like a weather model stepping in time.
- **Models:** C3 at w = 2 and U-Net v2 (−8 °C held out). **Test:** 48 t = 0 cubes of the held-out −8 °C experiments
  with a real future at every horizon.

**IoU (SSA ratio):**

| Δt | copy | diffusion direct | diffusion rollout | U-Net direct | U-Net rollout |
|---|---|---|---|---|---|
| 4 h | 0.894 | 0.904 (1.01) | 0.904 (1.01) | 0.902 (0.97) | 0.902 (0.97) |
| 12 h | 0.747 | 0.785 (1.01) | **0.797** (1.02) | **0.808** (0.97) | 0.790 (0.94) |
| 24 h | 0.611 | 0.651 (1.01) | 0.672 (1.06) | **0.679** (1.01) | 0.662 (0.94) |
| 48 h | 0.477 | 0.500 (1.01) | **0.519** (1.13) | 0.495 (1.26) | 0.493 (0.96) |
| 96 h | 0.323 | 0.346 (**1.04**) | **0.347** (1.28) | 0.297 (1.62) | 0.319 (1.36) |

(At 4 h both are one identical call; the small differences come from sampling noise.)

**Conclusions**
1. **Diffusion rollout gains IoU up to 48 h** (+0.012 to +0.021) and recovers more changes at 12–24 h, because it
   uses the model's most accurate horizon (4 h) many times.
2. **But errors pile up in the surface:** each step was trained only on *real* snow as input, never on its own
   output. Rollout SSA drifts from 1.06 (24 h) to 1.28 (96 h) and the ice error grows (0.052 → 0.076 at 96 h).
3. **At 96 h direct diffusion is the best option:** the same IoU as rollout with realistic surface (SSA 1.04).
4. **The U-Net behaves the other way:** rollout reduces its long-range blur (96 h SSA 1.62 → 1.36, IoU
   0.297 → 0.319), but it stays behind diffusion direct.
5. **Fix to try:** train on the model's own predictions as inputs (scheduled sampling), so rollout stops drifting.

### 11.9 What makes snow settle? (`04_settling.py`, `outputs/stage5/settling/`)
```bash
python stage5_research/04_settling.py      # CPU, < 1 min; reads outputs/stage4/alignment/<exp>.npz
```
- **Strain** = (sink of the top slab − sink of the bottom slab) / their distance: how much shorter the column got.
- **Candidate drivers:** snow type (DF or not), starting density, starting SSA, 1/T, gradient.
- **Test:** small linear models compared by **leave-one-out error** (20 experiments are few, so a driver only
  counts if it predicts experiments it wasn't fitted on). Baseline "predict the mean": LOO RMSE 9.4% strain.

**Final strain:** only fresh DF snow compacts: DF_light_grad_40_3 **32.9%**, DF_light_grad_10_3 20.9%,
DF_light_iso_3 18.0%, DF_light_iso_8 8.1%, DF_light_grad_100_3 ≈ 0. All 15 RG / FC / DH experiments ≤ 0.7%.

| model | LOO RMSE (% strain) ↓ |
|---|---|
| is_DF | **7.06** |
| is_DF + starting density | 7.06 |
| is_DF + starting SSA / + 1/T | 7.07 / 7.08 |
| starting SSA | 7.17 |
| temperature (1/T) alone / gradient alone | 9.32 / 9.35 |
| mean only | 9.41 |

- **Snow type is the only driver that helps** (Spearman ρ = 0.52, p = 0.02 with final strain). Adding density,
  SSA, temperature or gradient does not improve the leave-one-out error.
- **Temperature and gradient alone explain nothing** across all 20 experiments, because aged snow doesn't settle
  at any condition.
- **Within DF the pattern looks physical but rests on 5 points:** colder settles less (−8 °C: 8% vs −3 °C: 18%),
  and settling rises with gradient up to 40 K/m. DF at 100 K/m is the exception (≈ 0), even though its structure
  changes fastest. With one sample per condition this can't be separated from sample-to-sample variation.
- **Timing:** DF compaction is slow at first (≤ 2% in the first 24 h) and then runs at a steady 3.1–3.4% per day
  at −3 °C (1.7% per day at −8 °C) to the end, so it has not levelled off after 164 h.

### 11.10 Stage 5 with the physics-guided model (`outputs/stage5_phys_allk/`)
The same 560 held-out −8 °C cubes as §11.6 (8 per experiment × horizon, seed 0), w = 2 fixed in advance,
1 sample. Copy, physics and U-Net are unchanged, so only the diffusion row differs.
```bash
python stage5_research/02_evaluate.py --holdout -8 --diffusion_run outputs/stage4/diffusion_v2_phys_allk \
       --unet_run outputs/stage4/unet_v2 --guidance 2 --n_ens 1 --per_k_heldout 8 --out outputs/stage5_phys_allk
```

| held-out −8 °C | ice IoU ↑ | change recall | ice-frac err ↓ | SSA ratio | SSA err ↓ |
|---|---|---|---|---|---|
| copy | 0.607 | 0 | 0.024 | 1.06 | 0.095 |
| physics | 0.598 | 0.11 | 0.024 | 0.97 | 0.106 |
| U-Net | **0.633** | **0.50** | 0.053 | 1.10 | 0.173 |
| diffusion C3 (§11.6) | 0.630 | 0.41 | **0.027** | **1.04** | **0.081** |
| **diffusion PA (physics-guided)** | 0.620 | 0.45 | 0.030 | 1.05 | 0.096 |

By horizon (held-out, IoU / change recall / SSA err):

| Δt | C3 | PA | U-Net | copy |
|---|---|---|---|---|
| 4 h | **0.898** / 0.39 / 0.013 | 0.885 / 0.45 / 0.014 | 0.896 / 0.54 / 0.038 | 0.889 |
| 12 h | 0.786 / 0.41 / **0.032** | 0.772 / 0.46 / 0.042 | **0.803** / 0.51 / 0.046 | 0.749 |
| 24 h | 0.645 / 0.40 / **0.064** | 0.640 / 0.46 / 0.069 | **0.674** / 0.50 / 0.075 | 0.603 |
| 48 h | 0.482 / 0.44 / 0.135 | 0.481 / 0.45 / **0.108** | **0.493** / 0.50 / 0.195 | 0.471 |
| 96 h | **0.337** / 0.43 / **0.158** | 0.321 / 0.44 / 0.248 | 0.298 / 0.46 / 0.601 | 0.323 |

**Findings**
- **The validation choice held up:** on unseen −8 °C, PA is below C3 in IoU (0.620 vs 0.630) and SSA error
  (0.096 vs 0.081), matching the validation ranking. The held-out cubes weren't used to decide anything.
- **PA does learn more change:** change recall is higher at every horizon (0.45 vs 0.41 overall, +0.06 at 4–24 h).
  But the extra changes are not placed well enough to raise IoU.
- **Where PA helps:** 48 h SSA error 0.108 vs 0.135, the one horizon where it beats C3 clearly.
- **Where PA hurts most:** 96 h. Its IoU there is slightly below copying (0.321 vs 0.323), and its SSA error is
  0.248 vs 0.158. In the all-horizon set, 96 h is one of 24 horizons, not one of 5.
- **Physics as an input did not transfer better to the unseen temperature,** at least not in this confounded form.
  The physics forecast alone is below copying in IoU (0.598). So the channel adds little information about
  *where* ice changes, and mostly says *how much* the surface smooths.
- **Still true:** diffusion keeps realistic surfaces (SSA ratio ≈ 1.05) where the U-Net doesn't (1.10, 0.60 SSA err
  at 96 h). The U-Net still has the best IoU up to 48 h.

### 11.11 Stage 5 with the physics-only model (`outputs/stage5_phys/`)
Same 560 held-out −8 °C cubes, w = 2, 1 sample (copy / physics / U-Net rows unchanged from §11.10).

| held-out −8 °C, diffusion | ice IoU ↑ | change recall | ice-frac err ↓ | SSA ratio | SSA err ↓ |
|---|---|---|---|---|---|
| C3 (§11.6) | **0.630** | 0.41 | **0.027** | **1.04** | **0.081** |
| **P (physics only)** | 0.629 | 0.43 | 0.030 | 1.05 | 0.096 |
| PA (physics, all horizons, §11.10) | 0.620 | **0.45** | 0.030 | 1.05 | 0.096 |

By horizon (IoU / change recall / SSA err):

| Δt | C3 | P | PA |
|---|---|---|---|
| 4 h | **0.898** / 0.39 / 0.013 | 0.895 / 0.40 / 0.013 | 0.885 / 0.45 / 0.014 |
| 12 h | **0.786** / 0.41 / 0.032 | 0.780 / 0.42 / 0.032 | 0.772 / 0.46 / 0.042 |
| 24 h | 0.645 / 0.40 / **0.064** | **0.648** / 0.44 / 0.075 | 0.640 / 0.46 / 0.069 |
| 48 h | 0.482 / 0.44 / 0.135 | **0.486** / 0.46 / 0.150 | 0.481 / 0.45 / **0.108** |
| 96 h | **0.337** / 0.43 / **0.158** | 0.336 / 0.44 / 0.210 | 0.321 / 0.44 / 0.248 |

**Findings**
- **P and C3 are statistically the same on IoU:** paired over the 560 cubes, P − C3 = −0.0005 ± 0.002 (s.e.);
  P is better on 49% of cubes.
- **SSA error is a little higher for P** (+0.015 ± 0.010, about 1.5 s.e., mostly at 96 h and in RG_light_grad_100_8);
  change recall is a little higher (0.43 vs 0.41).
- **Physics as an input does not improve generalisation to the unseen temperature here.** A likely reason: the
  physics forecast is a smoothed copy of the input (its own IoU 0.598 is below copying), and the network can
  already compute such smoothing from the snow-now channel, so the channel adds little new information.
- **The all-horizon set (PA) is what lost ~0.01 IoU,** confirming the diagnosis in §10.10.

---

## 12. Problems met and decisions taken

| problem | what happened | decision / fix |
|---|---|---|
| PANGAEA "download all" | the zip-of-everything request returned HTTP 400 (too large) | download files individually |
| tape storage | first requests return 503 "loading from tape" | retry every 30 s; staging takes 1–5 min |
| too many parallel requests | 6 at once were refused | 2 at a time |
| settling | the same coordinates ≠ the same snow over time | measure the z-shift per height and track it (Stage 2+) |
| z orientation unknown | the files have no metadata | settling ≈ 0 at z = 0 and largest at z = 899, so z = 0 is the bottom |
| local per-cube registration | made the IoU worse | global tracking only |
| patch-builder cache | the first version evicted scans still needed, loading each scan twice | cache keyed by time, evicting scans < t |
| U-Net blur | a per-voxel loss gives the average future, which is blurry | the motivation for diffusion |
| ε-prediction failure | 2.4× too much ice; unstable without clamping | v-prediction (`--pred v`) |
| 41-scan experiment | DF_light_grad_100_3 is one scan short, undocumented | checked for a mid-sequence gap; most likely the last scan is missing |
| pretrained models | none exist for snow | train from scratch |
| GitHub size limit | 100 MB per file | push code + small outputs; pairs/samples/checkpoints stay local |
| broken placeholder scan | RG_light_iso_3 at 104 h has 40% of normal ice and passed the first check (< 20%) | flag scans > 30% from the median |
| undocumented time gap | RG_light_grad_40_8 scan 38 comes after the gap (step change 11% vs 3%) | `KNOWN_TIME_GAPS`, pairs rebuilt |
| DDIM bias | few-step sampling under-generates ice | full 1,000-step sampler for all results |
| Stage 5 crash | 32 cubes × 4 ensemble members = 128 at once exceeded a PyTorch upsampling size limit | batch = 32 / ensemble size; the pipeline only writes DONE on success |
| pkill / pgrep self-match | killing by command-line pattern also matched the shell running the command | kill by exact PID |
| `02_evaluate.py --quick` overwrote results | the quick test wrote into `outputs/stage5/` and replaced the real summary | restored with `git checkout`; `--quick` now writes to a temporary folder |
| pair-builder refactor crash | a `NameError` after splitting `01_make_pairs.py` into functions; both streams stopped before writing anything | fixed, checked with an undefined-name scan, relaunched; the pipeline aborts if any pair file is missing |
| loop waited forever | a finished tmux window idling at `read` still had the evaluate command in its command line, so `pgrep -f` matched it | close finished windows; check the real python process |

---

## 13a. Unattended pipeline (tmux)
```bash
tmux new -s snow 'bash run_pipeline.sh'    # already running as session "snow"; attach: tmux attach -t snow (detach: Ctrl-b d)
tail -f outputs/pipeline/pipeline.log      # one line per step start/end; each step's output in outputs/pipeline/<step>.log
```
`run_pipeline.sh` runs these steps in order. Every step skips work that's already finished, so it's safe to re-run.
1. **Stage 3 validation** (§9.6).
2. **Data:**
   - Waits for any download or pair job already running.
   - Then re-runs the download for all 20 experiments: finished ones are skipped, a complete zip is re-extracted,
     and a partial download resumes.
   - Then builds the pairs. They're written to a temporary file and renamed, so a crash never leaves half a file.
3. **In parallel:** Stage 4 diffusion training, Stage 4 U-Net training (both on the one GPU) and the physics
   calibration (CPU).
4. **Then:** the Stage 4 demo, followed by the Stage 5 evaluation.
5. **When finished,** it writes `outputs/pipeline/DONE`.

Follow-up run (`run_next.sh`, tmux session `snow3`, log `outputs/pipeline/next.log`, writes `outputs/pipeline/NEXT_DONE`):
Stage 3 v2 → validation → warm-started Stage 4 → score/select (§9.8, §10.9), the 40 K/m split (§11.7) and the
rollout comparison (§11.8), run as three parallel branches on the one GPU. The settling analysis (§11.9) is run separately on CPU.

Physics-guided run (`run_physics_allk.sh`, log `outputs/pipeline/phys_allk.log`, writes `outputs/pipeline/PHYS_ALLK_DONE`):
all-horizon pairs → train → score → select → Stage 5 (§10.10, §11.10).
Physics-only run (`run_physics.sh`, log `outputs/pipeline/phys.log`, writes `outputs/pipeline/PHYS_DONE`): same steps on C3's pairs (§10.11, §11.11).

## 13. Run times and resources
(1× H100 80 GB, 221 GB RAM)

| task | time |
|---|---|
| download + unzip one experiment | 3–15 min (plus 1–5 min of tape staging) |
| Stage 1 metrics, one experiment | ~10 min |
| Stage 2: alignment / patches / training (6k steps) / evaluation | 3 / 6 / 13 / 3 min |
| Stage 3: training (20k steps, 6.3 M params) / sampling 64 cubes × 1,000 steps | ~60 min / ~5 min |
| Stage 4: pairs per experiment / diffusion (30k steps, 12.6 M) / U-Net (10k) | 6–11 min / ~2.5 h / ~30 min |
| Stage 3 v2: training (40k steps, 12.7 M, sharing the GPU) / validation (512 cubes) | ~7 h / ~3 h |
| Stage 4 warm start (30k) / scoring | ~5.3 h / ~1.1 h (sharing the GPU) |
| Stage 5 grad 40 K/m: diffusion + U-Net training / evaluation | ~5.6 h / ~8 h (sharing the GPU) |
| rollout vs direct (48 cubes, 24 chained steps, full sampler) | ~11.5 h (sharing the GPU) |
| whole `run_next.sh` (all of the above in parallel) | ~13.7 h |
| all-horizon pairs (16 experiments, 2 streams) / physics-guided training (30k) / scoring / Stage 5 | ~10 min / 103 min / ~51 min / 2.6 h |
| physics-only run: training (30k) / scoring / Stage 5 | 104 min / 51 min / 2.6 h |
| RAM: one full experiment in memory | 64 GB |
| disk: all 20 experiments unzipped | ~140 GB |

---

## 14. Open questions and next steps
**Done since the first version of this list:** warm start from Stage 3 (§10.9), classifier-free guidance (§10.7),
a second held-out split (§11.7), autoregressive rollouts (§11.8), settling drivers (§11.9), Stage 3 on all
training experiments (§9.8), physics forecast as an input channel (§10.10, §10.11, §11.10, §11.11).

**Open questions**
- **Ice-amount and variety deficit (Stage 3).** Down from −23% to −15%, but generated cubes still cover only about
  half the real spread, and v2 ice is more fragmented (§9.8). Is this model size, training length, or the sampler?
- **Change recall vs realism.** Diffusion recovers fewer real changes than the U-Net (0.32 vs 0.42 at 40 K/m) but
  keeps realistic surfaces. Can one model have both? The warm start (§10.9) moved recall up and realism down.
- **Long horizons.** 96 h is the weakest point for every model; direct diffusion is best there but only ~0.03 IoU
  above copying.
- **Uncertainty.** 4-sample ensembles give rough probabilities (Brier 0.085 vs U-Net 0.067, §11.6). How many samples
  are needed for calibrated forecasts, and is a faster sampler possible without the DDIM ice bias (§9.6)?
- **Settling.** Only snow type explains it; within DF, one sample per condition can't separate temperature and
  gradient effects from sample variation, and DF at 100 K/m doesn't fit (§11.9).

**Next steps**
- **Physics information in a different form:** as an input the physics forecast was neutral (§10.11), probably
  because it is only a smoothed copy of the input. A physics *loss* or a physics-based *prior* for the noise
  (start sampling from the physics forecast instead of pure noise) would use it differently.
- **All horizons with a matched budget:** train ~5× longer, or weight draws so tested horizons keep most of them,
  to see whether the in-between horizons help as extra data (§10.10).
- **Scheduled sampling for rollouts:** train on the model's own predictions as inputs so chained 4 h steps stop
  drifting in SSA (§11.8).
- **A third held-out split, `type:FC`:** an unseen *snow type* is the hardest generalisation test (`snowlib/splits.py`
  already supports it).
- **Larger cubes (128³)** for more context; the coarse halo (C5, §10.8) didn't help, full resolution might.
- **A real vapour-diffusion simulation** as the physics reference, instead of the calibrated coarsening model.
- **Warm start with a better prior:** retry §10.9 once Stage 3 no longer makes fragmented ice.

---

## 15. References
- Dick O., Calonne N., Hagenmuller P., Laurent B. (2026). Time series and videos of 3D snow images: 20 scenarios of
  dry snow metamorphism monitored by X-ray tomography. PANGAEA. https://doi.org/10.1594/PANGAEA.992556
- Dick O., Calonne N., Laurent B., Hagenmuller P. (2026). Monitoring dry snow metamorphism using 4D tomography across
  20 experimental conditions. ESSD. https://doi.org/10.5194/essd-2026-36
- Ho J., Jain A., Abbeel P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS.
- Nichol A., Dhariwal P. (2021). Improved Denoising Diffusion Probabilistic Models (cosine schedule). ICML.
- Song J., Meng C., Ermon S. (2021). Denoising Diffusion Implicit Models (DDIM). ICLR.
- Salimans T., Ho J. (2022). Progressive Distillation for Fast Sampling of Diffusion Models (v-prediction). ICLR.
- Ronneberger O., Fischer P., Brox T. (2015). U-Net. MICCAI; Çiçek et al. (2016). 3D U-Net. MICCAI.
- Lorensen W., Cline H. (1987). Marching Cubes. SIGGRAPH.
- Naiff D. et al. (2025/26). Controlled Latent Diffusion Models for 3D Porous Media Reconstruction (PoreGen),
  https://arxiv.org/abs/2503.24083
