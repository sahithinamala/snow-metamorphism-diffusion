# Snow metamorphism: from data to conditional diffusion

Learning project: predict how a 3D snow microstructure evolves, first with a simple network, then with a
conditional diffusion model, using real X-ray tomography time series.

Data: Dick et al. 2026, PANGAEA [10.1594/PANGAEA.992556](https://doi.org/10.1594/PANGAEA.992556),
paper [10.5194/essd-2026-36](https://doi.org/10.5194/essd-2026-36). Downloaded to
`/home/ubuntu/us-west-3-fs/sahithi/_exp/data/` (so far: `DF_light_grad_10_3_seg/` and `Videos/`).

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
  torch_data.py          PyTorch datasets: CubePairs (now, future) and Cubes (single real cubes)
  models.py              UNet3D (Stage 2) and DenoiserUNet3D (Stage 3+, takes noise level + conditions)
  diffusion.py           DDPM maths: noise schedule, forward noising, loss, reverse sampling
stage1_explore/          00 download, 01 inspect, 02 visualize, 03 metrics, 04 render3d
stage2_baseline/         01 alignment, 02 make_patches, 03 train, 04 evaluate
stage3_diffusion/        01 forward_diffusion, 02 train_ddpm, 03 sample
outputs/stage{1,2,3}/    figures, logs, checkpoints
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
| 3 Diffusion | unconditional DDPM on 64³ cubes: forward noise, ε-prediction, reverse sampling | **in progress**: training |
| 4 Conditioning | condition on initial structure + temperature + gradient + Δt | needs more experiments downloaded |
| 5 Research | hold out a condition, predict it, compare vs. real scans, baseline and physics | |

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

**Findings:** *(to be added when training finishes)*

---

## Stage 4 (planned): Environmental conditioning
- Inference becomes `noise + this snow now + temperature, gradient, Δt → this snow Δt later`.
  - The current cube goes in as an extra input channel.
  - The conditions become a vector added to the noise-level embedding. `DenoiserUNet3D(in_ch=2, cond_dim=3)`
    already supports this.
- Two things this gives over Stage 2:
  - The results are sharp.
  - Sampling several times gives **several plausible futures**. Where they agree the model is confident;
    where they differ it's uncertain.
- **Needs more experiments.** For example `DF_light_grad_100_3`, `DF_light_iso_3`, `DF_light_iso_8` and
  `RG_light_grad_10_3`, which vary one factor at a time. Download a couple at a time.

## Stage 5 (planned): Research experiments
- Hold out an entire condition (e.g. all −8 °C runs), predict its future from its first scan, and compare
  with the real scans.
- Measures: SSA / density / grain-size curves over time, and change recall.
- Compare against the Stage 2 U-Net and a physical simulation.
