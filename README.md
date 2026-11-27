# Snow metamorphism: from data to conditional diffusion

Learning project: predict how a 3D snow microstructure evolves, first with a simple network, then with a
conditional diffusion model, using real X-ray tomography time series.

Data: Dick et al. 2026, PANGAEA [10.1594/PANGAEA.992556](https://doi.org/10.1594/PANGAEA.992556),
paper [10.5194/essd-2026-36](https://doi.org/10.5194/essd-2026-36). Downloaded to
`/home/ubuntu/us-west-3-fs/sahithi/_exp/data/` as unzipped zarr folders, `<name>_seg/<name>_seg.zarr/array`,
plus `Videos/`. All 20 experiments are being fetched with `stage1_explore/00_download.py`, 2 at a time.

## Setup
```bash
cd /home/ubuntu/us-west-3-fs/sahithi/_exp/code
source .venv/bin/activate   # python 3.10: zarr<3, numpy, scipy, scikit-image, matplotlib, pandas, torch 2.6 (CUDA)
```
Hardware used: 1× H100 80 GB, 221 GB RAM.

## Layout
```
snowlib/                 shared code, used by every stage
  dataset.py             find/open experiments, decode conditions from names, constants
  metrics.py             ice fraction, density, SSA, grain size, change between scans
  alignment.py           measure the settling and track snow through it (Stage 2+)
  torch_data.py          PyTorch datasets: CubePairs, Cubes (Stage 3), CondPairs (Stage 4+, with conditions)
  models.py              UNet3D (Stage 2) and DenoiserUNet3D (Stage 3+, takes noise level + conditions)
  diffusion.py           DDPM maths: schedule, forward noising, ε/v-prediction loss, DDPM + fast DDIM sampling
  physics.py             physics baseline: curvature-driven coarsening + Arrhenius rate law (Stage 5)
stage1_explore/          00 download, 01 inspect, 02 visualize, 03 metrics, 04 render3d
stage2_baseline/         01 alignment, 02 make_patches, 03 train, 04 evaluate
stage3_diffusion/        01 forward_diffusion, 02 train_ddpm, 03 sample
stage4_conditional/      01 make_pairs, 02 train (--kind diffusion|unet), 03 demo
stage5_research/         01 calibrate_physics, 02 evaluate
outputs/stage{1..5}/     figures, csv tables, logs (in git) + checkpoints, cube pairs, samples (NOT in git: too
                         large for GitHub's 100 MB file limit; regenerate with the scripts, see .gitignore)
```

## The data in brief
- **What it is:** 20 experiments. Each one is a ~1 cm snow sample kept 7 days in a cold room and CT-scanned every 4 h.
- **One experiment** is one zarr array `a` of shape `(t, z, y, x) = (42, 900, 1300, 1300)`, uint8.
  - Values: **0 = air, 1 = ice**. Voxel size is 8.5 µm.
  - **t** is time: scan t was taken at t × 4 h.
  - **z** is height: 0 is the bottom of the sample.
  - **y, x** are horizontal position.
- **Conditions are in the name:** `DF_light_grad_10_3` means snow type DF, light density, temperature
  gradient 10 K/m (`iso` = 0), mean temperature −3 °C.
- **How it's stored:** zarr cuts the array into 7,168 compressed blocks of 3 × 113 × 163 × 163, one file
  each, named by block index `t.z.y.x`. Slicing `a[...]` reads only the blocks it needs.
  - One scan is 1.5 GB in RAM and the full series is 64 GB.
  - So always read slices or cubes (`a[t, z]`, `a[t, z0:z1, y0:y1, x0:x1]`), never `a[:]`.

## Roadmap
| Stage | Goal | Status |
|---|---|---|
| 1 Understand | download, open, visualise, quantify change per 4 h | **done** (DF_light_grad_10_3) |
| 2 Baseline | 3D U-Net: cube now → same snow 24 h later; data, loss, evaluation | **done** |
| 3 Diffusion | unconditional DDPM on 64³ cubes: forward noise, ε/v-prediction, reverse sampling | run 1 (ε) failed and diagnosed; **run 2 (v) training** |
| 4 Conditioning | condition on initial structure + temperature + gradient + Δt | code written and smoke-tested; **building data** (downloads running) |
| 5 Research | hold out a condition, predict it, compare vs. real scans, baseline and physics | code written; waits for Stage 4 models |

---

## Stage 1: Understand the dataset
```bash
python stage1_explore/00_download.py DF_light_grad_10_3   # waits for PANGAEA tape staging, unzips
python stage1_explore/01_inspect.py  DF_light_grad_10_3   # shape, size, values
python stage1_explore/02_visualize.py DF_light_grad_10_3  # slices, zoom, change maps, gif (~30 s)
python stage1_explore/03_metrics.py  DF_light_grad_10_3   # SSA, density, ... for all 42 scans (~10 min)
python stage1_explore/04_render3d.py DF_light_grad_10_3   # 3D surface render (~1 min)
```
Outputs: `outputs/stage1/DF_light_grad_10_3/`.

**Findings**
- **The transformation is visible.** At 0 h the ice is thin needles and broken branches (fresh-snow
  fragments). By 164 h it's fewer, thicker, rounded grains. See `zoom_over_time.png` and `render3d.png`.
- **Each 4 h step is small.** Only 0.8–2.8% of voxels flip, and gained ≈ lost: ice is redistributed, not
  created. The change happens as thin rims on grain surfaces (`change_maps.png`).
- **Numbers over 7 days** (`metrics_over_time.png`, `metrics.csv`; computed on the centre 400³ cube):

  | | 0 h | 164 h | |
  |---|---|---|---|
  | SSA (surface per kg of ice) | 64.7 m²/kg | 37.7 m²/kg | −42%, smooth decay: the clearest metamorphism signal |
  | optical grain diameter | 101 µm | 174 µm | coarsening |
  | density | 85 kg/m³ | 107 kg/m³ | mostly settling |
  | separate ice pieces | 283 | 124 | small bits vanish or merge |
- **The snow settles, which is important for everything after Stage 1.**
  - The column compacts downward: about 0.3 voxel per 4 h near z = 0, and about 4 voxels per 4 h near the
    top, which sinks 1.4 mm in total. So **z = 0 is the bottom**.
  - A fixed (z, y, x) position does *not* follow the same grain over time.
  - The settling is also visible as sloping stripes in `vertical_profiles.png`.
- **Data quirk:** the last z layer (z = 899) is empty in 37 of 42 scans, so exclude it.
- **Where the constants come from:** `VOXEL_UM` (8.5 µm) and `HOURS_PER_SCAN` (4) are from the PANGAEA
  abstract, not the files. `ICE_DENSITY` (917 kg/m³) is a physical constant.

---

## Stage 2: Simple prediction baseline
```bash
python stage2_baseline/01_alignment.py    DF_light_grad_10_3         # measure settling, check tracking (~3 min)
python stage2_baseline/02_make_patches.py DF_light_grad_10_3 --k 6   # 64³ cube pairs, now -> +24 h (~6 min)
python stage2_baseline/03_train.py        DF_light_grad_10_3 --k 6   # 3D U-Net, 6000 steps (~13 min)
python stage2_baseline/04_evaluate.py     DF_light_grad_10_3 --k 6   # vs. copy / smooth baselines
```
Outputs: `outputs/stage2/DF_light_grad_10_3/`. Key files: `alignment_check.png`, `run_k6/training_curves.png`,
`run_k6/examples.png` and `run_k6/eval_summary.csv`.

**Design**
- **Task:** input is a 64³ cube at time t. The target is the *same snow* 6 scans (24 h) later, with its z
  position tracked through the settling.
- **Split by position:** train on x < 800, validate on x ≥ 864, so validation snow is never seen in training.
  There are 14,400 training pairs and 2,880 validation pairs, stored bit-packed in `patches_k6_n64.npz`.
- **Model and training:** a 3D U-Net (1.5 M parameters) trained with BCE loss. Augmentation flips and swaps
  y/x only, never z, because gravity and the temperature gradient act along z.

**Findings**
- **Tracking the settling is essential.** The IoU between a cube and the same snow 24 h later is 0.08 at the
  same coordinates and 0.39 when tracked.
- **Results** (mean over 2,880 validation cubes, predicting 24 h ahead):

  | method | voxel acc | ice IoU | change recall | ice-frac error | SSA ratio |
  |---|---|---|---|---|---|
  | copy input | 0.919 | 0.420 | 0.00 | 0.011 | 1.08 |
  | smooth input (σ=1) | 0.920 | 0.420 | 0.02 | 0.011 | 1.06 |
  | 3D U-Net | **0.930** | **0.431** | **0.32** | 0.022 | **1.03** |

  What the columns mean:
  - *Change recall:* the share of voxels that really changed that the method got right.
  - *SSA ratio:* predicted SSA ÷ true SSA. 1 is right; above 1 means not rounded enough.
- **"Copy input" is a strong baseline**, because most voxels don't change. Voxel accuracy is misleading for
  that reason, so judge with IoU, change recall and SSA instead.
- **The U-Net learns real change** (32% change recall, SSA closest to the truth), but its probability map is
  **blurry**. When unsure where an edge goes, it predicts about 50% along the whole uncertain area, and
  thresholding then deletes that ice (the ice-fraction error doubles).
  - This is the built-in limit of predicting one *average* future with a per-voxel loss.
  - It's the reason for Stage 3.
- **Small inconsistency:** the IoU printed in the training log pools all voxels (copy = 0.435), while the
  table averages per cube (0.420).

---

## Stage 3: Diffusion model (unconditional DDPM)
```bash
python stage3_diffusion/01_forward_diffusion.py   # visualise noising + schedules (no training, seconds)
python stage3_diffusion/02_train_ddpm.py          # train the denoiser, 20k steps (~60 min)
python stage3_diffusion/03_sample.py --n 64       # generate new cubes + compare with real snow (~5 min)
```
Outputs: `outputs/stage3/` (`forward_process.png`) and `outputs/stage3/ddpm_uncond/` (checkpoint
`last.pt`, `training_curves.png`, `reverse_process.png`, `gallery.png`, `statistics.png`, `render3d_generated.png`).

**Concepts** (the formulas are in `snowlib/diffusion.py`)
- **Scaling:** air = −1 and ice = +1, because diffusion works on continuous values. Generated values > 0 count as ice.
- **Forward diffusion** (fixed, nothing learned): `x_t = √ᾱ_t · snow + √(1−ᾱ_t) · noise`, for t = 0 … 999.
  ᾱ_t is the share of the snow signal left, going from 1 (all snow) to 0 (all noise).
- **Noise schedule:** we use *cosine* (Nichol & Dhariwal 2021), which removes the signal evenly over all
  1,000 steps.
  - The original *linear* schedule reaches pure noise by t ≈ 500, which wastes half the steps.
  - Both are plotted in `forward_process.png`.
- **Noise prediction and training loss:** pick a random t, noise a real cube to x_t, and ask the network for
  the noise. The loss is `MSE(noise, model(x_t, t))`.
- **The network** is `DenoiserUNet3D` (6.3 M parameters). It's a U-Net with residual blocks, and it is also
  given the noise level t as a sinusoidal embedding added inside every block.
- **EMA:** a slowly averaged copy of the weights (decay 0.999) is used for sampling, because it gives cleaner samples.
- **Reverse diffusion / sampling:** start from pure noise and apply the denoiser 1,000 times. Each step
  removes the predicted noise and adds back a little fresh noise, except at the last step.

**What inference gives in Stage 3**
- A brand-new 64³ ice/air cube that looks like real snow, and a different one for each starting noise.
- It's not a prediction and can't be controlled: the model was trained on cubes from all 42 scans, so a
  sample's "age" is random.
- So it's judged by **distributions**: do generated cubes have the same spread of ice fraction, surface per
  ice voxel (∝ SSA) and grain count as real cubes?
- There's also a memorisation check: the closest training cube should not be a near-copy.

**Findings**
- **Run 1 used ε-prediction** (`outputs/stage3/ddpm_uncond_eps/`, 20k steps).
  - **The shapes are right:** surface per ice voxel is 0.345, against 0.342 for real snow, and the grains are round and smooth.
  - **The amount of ice is wrong:** an ice fraction of **0.255 against 0.108** real, and 19 separate pieces per cube against 5.6.
  - **It doesn't memorise:** generated cubes are no closer to the training cubes than real held-out cubes are (best IoU 0.22 vs 0.22).
- **Why it failed:**
  - At t ≈ 999, ᾱ = 2.4×10⁻⁹. Turning a noise guess into a clean-cube guess divides by √ᾱ, which multiplies any error about 20,000×.
  - Clamping that guess to [−1, 1] makes it ±1 at random, so the samples drift toward 50% ice.
  - Without the clamp, values explode (±120) and cubes come out either all ice or no ice (per-cube sd 0.35).
  - A more stable reverse-step formula didn't help, so the error is in the model's own predictions, not in the sampler.
- **Fix:** **v-prediction** (`--pred v`, now the default), where the network predicts `v = √ᾱ·ε − √(1−ᾱ)·x0`.
  - Both the clean cube and the noise can be recovered from v without dividing by anything small.
  - Run 2 (`outputs/stage3/ddpm_uncond_v/`) is still training.
    - At step 9,000 of 20,000, the validation loss per noise level is t10 = 0.035, t100 = 0.004, t300 = 0.009,
      t600 = 0.020 and t900 = 0.065.
    - With v the loss is now **highest at high noise**, where the model must guess the overall structure from
      almost nothing. That's the sensible place for the difficulty, and the opposite of run 1, where it was
      highest at t10.
    - These numbers can't be compared directly with run 1, because the targets are different (v vs ε).
    - Step 16,000 (48 min): t10 = 0.021, t100 = 0.002, t300 = 0.007, t600 = 0.018, t900 = 0.062.
    - Samples are still to come.
- **Lesson:** the textbook choice (ε) assumes data centred near 0. Our data is ~90% air, i.e. mostly −1, and
  the cosine schedule's last steps are extreme, so a numerically stable parameterisation matters.

---

## Stage 4: Environmental conditioning
```bash
python stage4_conditional/01_make_pairs.py                               # all experiments, waits for downloads (~7-11 min each)
python stage4_conditional/02_train.py --kind diffusion --holdout -8     # conditional DDPM (~2.5 h)
python stage4_conditional/02_train.py --kind unet      --holdout -8     # same-size conditional U-Net baseline (~30 min)
python stage4_conditional/03_demo.py  --holdout -8                      # does the model respond to the conditions?
```
**Design**
- **Inference** is `noise + snow now + [temperature, gradient, Δt] → snow Δt later`.
  - The snow now goes in as a 2nd input channel.
  - The conditions are a vector scaled to about 0–1 (`Experiment.cond_vector`) and added to the
    noise-level embedding inside every block.
  - Snow type and density are *not* given as numbers; the model sees them in the structure.
- **Pairs** (`01_make_pairs.py`):
  - Every experiment is loaded fully into RAM (64 GB, about 90 s with 8 threads) and its own settling is measured.
  - Then, for every start scan t and horizon **Δt ∈ {4, 12, 24, 48, 96} h**, 64³ cube pairs are cut:
    16 from the train side (x < 800) and 4 from the val side (x ≥ 864).
  - That's about 3,280 pairs per experiment, saved to `outputs/stage4/pairs/<exp>.npz`.
  - Empty or missing scans are detected and skipped (the Readme warns about two experiments).
- **Training** (`02_train.py`):
  - `--holdout -8` removes *every* −8 °C experiment entirely: `DF_light_iso_8` and `RG_light_grad_{10,40,100}_8`.
  - Both models use the same 12.6 M-parameter network (channels 32-64-128-256), so the comparison is fair.
    - Diffusion: v-prediction, 30k steps.
    - U-Net: BCE loss, noise level fixed at 0, 10k steps.
- **Pretrained models: none used.** A search (Nov 2026) found no pretrained model for snow. The closest are
  3D diffusion models for porous rock (PoreGen/DiffSci, weights unclear) and medical CT/MRI latent diffusion
  (NVIDIA MAISI, MONAI BraTS), which were trained on very different data. So both models train from scratch.
  Warm-starting from our own Stage 3 model is a possible later experiment.
- **New helper: fast sampling.** `Diffusion.sample_fast` (DDIM, Song et al. 2021) visits 100 of the 1,000
  noise levels, about 10× faster with the same trained model.

**Findings so far** (data being built)
- **Progress:**
  - 10 of 20 experiments are downloaded (~2 at a time, each waits a few minutes for PANGAEA's tape storage).
  - Pairs are built for 5: about 3,280 per experiment, 6–11 min each.
  - Both training modes are smoke-tested OK.
- **Settling differs a lot between experiments.** Total sinking over the experiment is measured per
  experiment (`outputs/stage4/alignment/`):

  | experiment | top of sample | bottom |
  |---|---|---|
  | DF_light_iso_3 (0 K/m, −3 °C) | 144 voxels (1.2 mm) | 8 |
  | DF_light_grad_10_3 | 170 | 12 |
  | DF_light_grad_40_3 | 266 | 18 |
  | DF_light_grad_100_3 | **4** | 6 |
  | DF_light_iso_8 (0 K/m, −8 °C) | 65 | 3 |
  - So every experiment gets its own settling correction.
  - Colder snow settles less: −8 °C sinks about half as much as −3 °C.
  - At 100 K/m there's almost no settling, yet that sample changes fastest of all (7–17% of voxels per 4 h).
    The strong gradient seems to stiffen the structure quickly.
  - These are observations from single runs, not established trends yet.
- **`DF_light_grad_100_3` has only 41 scans**, and the Readme doesn't mention it.
  - No step shows the doubled change a missing *middle* scan would cause. The biggest step (9→10) is also the
    biggest in DF_light_grad_40_3, which has all 42.
  - So most likely the *last* scan (164 h) is missing, and time stays t × 4 h. Treat this as likely, not confirmed.

---

## Stage 5: Research experiments
```bash
python stage5_research/01_calibrate_physics.py --holdout -8   # fit the physics baseline on training experiments only
python stage5_research/02_evaluate.py          --holdout -8   # all predictors on held-out −8 °C + in-distribution
```
**Design**
- **Held-out condition:** all −8 °C runs.
  - Training only has −3 °C and −17 °C, so this tests whether the model can **interpolate in temperature**.
  - The held-out runs have gradients 0, 10, 40 and 100 K/m, all seen in training at other temperatures.
- **Predictors compared:**

  | predictor | what it is |
  |---|---|
  | copy | nothing changes |
  | physics | curvature-driven coarsening (see below) |
  | unet | conditional U-Net, one deterministic answer thresholded at 0.5 |
  | diffusion | conditional DDPM: 1 sample for the scores, an ensemble of 4 to show uncertainty |
- **The physics baseline** (`snowlib/physics.py`):
  - Curved ice surfaces sublimate and flat ones grow, so the ice smooths out at constant mass.
  - The model blurs the ice and re-thresholds it at the *same* ice fraction, with blur σ² = 2·D·Δt.
  - The rate follows an Arrhenius law, ln D = a − b/T + c·grad, fitted on the training experiments only.
  - **Limits:** it ignores the gradient's real physics (vapour flux along z, faceting, depth hoar) and the
    settling. It's a physics-*inspired* baseline, not a full snow simulator. A real simulation, which would
    solve vapour diffusion in the pores, is out of scope here.
  - A smoke test on 1 experiment showed the σ needed to match the real surface loss grows from about 0.9 (4 h)
    to about 4.9 (96 h), roughly diffusive as the model assumes.
- **Scores:**
  - Ice IoU, change recall, ice-fraction error and SSA ratio per cube, vs Δt.
  - The **SSA trajectory**: predict from the first scan only and compare the predicted SSA decay curve with
    the real one over 4–96 h.
  - In-distribution scores alongside, to measure the generalisation gap.

**Findings:** *to come after training.*
