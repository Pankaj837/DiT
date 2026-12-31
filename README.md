# Rectified Flow DiT — Class-Conditional CIFAR-10

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![Generative](https://img.shields.io/badge/Generative-Rectified%20Flow-6f42c1)
![License](https://img.shields.io/badge/License-MIT-green)
[![CI](https://github.com/Pankaj837/DiT/actions/workflows/ci.yml/badge.svg)](https://github.com/Pankaj837/DiT/actions/workflows/ci.yml)

A from-scratch PyTorch implementation of a **Diffusion Transformer (DiT)** trained
with the **Rectified Flow** objective — the straight-line flow-matching formulation
used in Stable Diffusion 3 and Flux — for class-conditional image generation on
CIFAR-10.

The core question this project investigates: **how much image quality is left when a
Rectified Flow model samples with very few steps?** It is measured with a step-count
ablation (1 → 50 Euler steps) evaluated via FID. Short answer: 8 steps are usable
(FID 46.5 vs 38.7 at 50), 1 and 2 steps are not (332 and 143).

---

## At a glance

|            |                                                                                          |
| ---------- | ---------------------------------------------------------------------------------------- |
| Model      | DiT-S/2, 32.5M parameters                                                                |
| Objective  | Rectified Flow (velocity regression)                                                     |
| Dataset    | CIFAR-10, class-conditional (10 classes)                                                 |
| Guidance   | Classifier-free guidance (CFG), 10% label dropout during training                        |
| Training   | 30,000 steps, bf16, AdamW, cosine LR, EMA weights                                        |
| Evaluation | FID (5k samples vs 5k training images) at 1/2/4/8/50 sampling steps; class-conditioning accuracy (1,000 samples) |
| Hardware   | Kaggle free-tier GPU (T4/P100), session-limited                                          |

---

## Why Rectified Flow

Standard diffusion models (DDPM) learn a score field along a _curved_ noise-to-data
path, which is why they typically need dozens to hundreds of sampling steps.
Rectified Flow instead trains the network to regress the velocity along the
**straight-line interpolation** between a noise sample and a data sample:

```text
x_t      = (1 - t) * x0 + t * x1        # x0 ~ N(0, I) noise, x1 ~ data, t ~ U(0, 1)
v_target = x1 - x0
loss     = MSE(v_theta(x_t, t, y), v_target)
```

Sampling is just Euler integration of `dx/dt = v_theta(x_t, t, y)` from `t=0` to `t=1`.
Straight _training_ paths do not make the _learned_ paths straight. Many noise-image lines
cross at the same `x_t`, and the network learns their average velocity, so the sampling paths
still bend. At `t=0` that average is (class mean - noise): a single Euler step gives nearly the
same blurry class average whatever the noise. Liu et al. straighten the paths with a second
round of training ("reflow"), which this project does not do. It has no DDPM/DDIM baseline
either, so it shows how this model behaves at few steps, not that it beats other samplers.

## Architecture

- **DiT-S/2**: 2×2 patchify on 32×32 CIFAR images (16×16 = 256 patch tokens),
  hidden size 384, depth 12, 6 attention heads, 32.5M params.
- **adaLN-Zero conditioning**: each transformer block predicts 6 modulation vectors
  (shift/scale/gate for attention and MLP) from a conditioning vector `c = t_emb + y_emb`.
  Modulation layers are zero-initialized so the network starts as an identity function —
  this is the standard trick that makes DiT training stable from step 0. (The reported run
  did not actually get this; see [Known issues in the reported run](#known-issues-in-the-reported-run).)
- **Timestep embedding**: sinusoidal embedding of continuous flow-time `t ∈ [0,1]`, fed
  through an MLP.
- **Label embedding**: a learned embedding table with an extra "null" row, randomly
  substituted in during training (`class_dropout_prob=0.1`) to enable classifier-free
  guidance at inference.

## Engineering: built for interrupted compute

Kaggle's free tier kills sessions at ~9 hours, so the training loop was built around
that constraint rather than around it being an inconvenience:

- `train.py` **always** checkpoints (model, EMA, optimizer, step) every N steps and
  **always** tries to resume from `--ckpt_path` at startup — the exact same launch
  command works for a first run or the Nth resume.
- Checkpoint writes are atomic (`write to .tmp → os.replace`) so a session getting
  killed mid-write can't corrupt the checkpoint.
- A `--time_budget_hours` flag exits cleanly with a final checkpoint _before_ Kaggle
  force-kills the process.

## Results

### Retrained after the bug fixes (same 30k-step budget)

Testing this repository surfaced bugs in the code behind the original run (see
[Known issues in the reported run](#known-issues-in-the-reported-run)): the initialization was wrong
(adaLN-Zero was silently undone, among other things), and the EMA weights still held about 5% of the random init. After fixing
them, the model was retrained with **the same training budget** — DiT-S/2, 30,000 steps, effective batch 128
(`--batch_size 32/64 --grad_accum 4/2` to fit a 6 GB RTX 3050 Laptop GPU), bf16, cosine LR, plus `--ema_warmup` —
and evaluated with 5,000 samples at CFG 1.5 (`fid_eval.py`, `class_eval.py`). FID compares them with the first 5,000
training images; so few images push FID up, so these values are not comparable with published 50k-sample FIDs. The FID
code also had small fixes between the two runs (last rows of the known-issues table).

| Sampling steps | FID, original run | FID, retrained |
| ---: | ---: | ---: |
| 1 | 396.60 | **332.23** |
| 2 | 323.10 | **142.87** |
| 4 | 270.52 | **65.08** |
| 8 | 222.46 | **46.53** |
| 50 | 174.56 | **38.68** |

| Class-conditioning accuracy (50 steps, 1,000 samples) | Original run | Retrained |
| --- | ---: | ---: |
| Overall | 28.7% | **73.2%** |
| Best / worst class | ship 100% / horse 0% | frog 92% / dog 51% |

- **4.5x lower FID at 50 steps** and **4.8x lower at 8 steps**, from the same number of training steps: the
  step budget was not what held the original run back. The fixes were applied together, so their separate shares are unknown.
- **8 steps already reach FID 46.5**, within 8 points of 50 steps. With guidance each step runs the network twice
  (with and without the label), so that is 16 network evaluations per image instead of 100.
- **1 and 2 steps fail.** In the 1-step grid the 8 images of a class are almost the same blur: they differ by 3 of 255 grey
  levels on average, against 52 at 50 steps. This is the class average described in [Why Rectified Flow](#why-rectified-flow).
- Conditioning now works for every class (51-92%, from 100 images each, so give or take up to 10 points).
- The classifier used by `class_eval.py` reaches 86.6% on the real CIFAR-10 test set. The original run's accuracy
  was scored by a different classifier (from a separate notebook, ~79% train accuracy), so the two accuracy columns
  are only roughly comparable.

| Retrained, 1 step | Retrained, 8 steps | Retrained, 50 steps | Original run, 50 steps |
| :---: | :---: | :---: | :---: |
| ![](samples/retrained/steps_001.png) | ![](samples/retrained/steps_008.png) | ![](samples/retrained/steps_050.png) | ![](samples/steps_050.png) |

**Weights:** the retrained EMA weights (130 MB) are attached to the
[`retrained-30k` release](https://github.com/Pankaj837/DiT/releases/tag/retrained-30k):

```bash
python sample.py --ckpt_path dit_s2_cifar10_rf_ema_30k.pt --steps 1 2 4 8 50 --cfg_scale 1.5 \
    --out_dir outputs/samples
```

The sections below describe the **original run**. Its numbers are kept as they were reported.

### FID vs. number of sampling steps (original run)

5,000 generated samples per step count, CFG scale 1.5, compared against real CIFAR-10
via Inception-based FID:

| Steps |  FID ↓ |
| ----: | -----: |
|     1 | 396.60 |
|     2 | 323.10 |
|     4 | 270.52 |
|     8 | 222.46 |
|    50 | 174.56 |

FID decreases as the step count increases, which any ODE sampler should show, so this
is a sanity check and not evidence for Rectified Flow in particular. The images were poor
at every step count.

### Class-conditioning accuracy (original run)

A separate classifier was trained on real CIFAR-10 (5 epochs, reaching ~79% train
accuracy) and used to check whether generated images actually match their intended
class label — i.e., is conditioning steering generation, independent of overall
image realism?

**Overall: 28.7%** (287/1000), vs. 10% chance for 10 classes.

| Class | Accuracy |
| ----- | -------- |
| ship  | 100.0%   |
| deer  | 97.0%    |
| bird  | 31.0%    |
| truck | 24.0%    |
| dog   | 19.0%    |
| cat   | 8.0%     |
| car   | 5.0%     |
| frog  | 2.0%     |
| plane | 1.0%     |
| horse | 0.0%     |

### Interpretation (original run)

**My first diagnosis was wrong.** I blamed the high FID and the lopsided class accuracy on the
short training (30,000 steps). Retraining with the bugs fixed and the *same* number of steps gave
FID 38.7 and 73.2%, so the budget was not the main cause.

The 100% for ship and 97% for deer do not prove that those classes were learned either: a classifier
that puts most blurry images into a few favourite classes gives the same table. The predictions of
that run were not saved, so this cannot be checked any more.

## Known issues in the reported run

Adding a test suite to this repository surfaced bugs in the code that produced the results above.
They are fixed now; the reported numbers still come from the original run and were **not** recomputed.

| Issue in the original code | Effect on the reported run | Fixed |
|---|---|---|
| `DiT.__init__` zero-initialized the adaLN modulation layers, then re-initialized every `nn.Linear` with Xavier | **No adaLN-Zero**: blocks did not start as the identity, and the output layer did not start at zero | Reference DiT init order; a test checks every block is the identity at init |
| Label embedding, timestep MLP and patch embedding used other initial values than the reference DiT (label embedding: standard deviation 1.0 instead of 0.02) | Unknown on its own; changed together with the row above | Reference DiT values |
| EMA with a constant decay of 0.9999 from step 0 | After 30k steps ~5% of the EMA weights were still the random init (0.9999³⁰⁰⁰⁰ ≈ 0.05), and samples come from the EMA | `--ema_warmup` ramps the decay up. It also averages over fewer steps: the decay reaches 0.9997, not 0.9999, by step 30,000 |
| `--amp` always used bf16 | Kaggle's T4 / P100 have no native bf16, so mixed precision gave little or no speed-up | bf16 where supported, otherwise fp16 with loss scaling |
| Checkpoints stored one fewer step than completed | A resumed run repeated one update | `step` now counts completed updates |
| After a resume, `train.py` repeated the same order of images and noise as the session before | The retrained run also used that version, so any session it resumed saw repeated batches; probably a small effect | The seed now depends on the step reached |
| FID's real images were randomly flipped training images, recomputed for each step count, with no seed | Small run-to-run noise in FID | Real statistics computed once from un-augmented images; seeded samples |
| `sample.py` / `fid_eval.py` `--use_ema` could not be switched off | — | `--no_ema` |

Retraining with all the fixes at the same budget gave much better samples: FID at 50 steps fell from 174.56 to 38.68 (see the top of [Results](#results)).

## Sample grids (original run)

Fixed noise + fixed labels across all step counts, so each grid cell is directly
comparable at 1 vs. 50 steps (10 classes × 8 samples per grid):

| 1 step | 8 steps | 50 steps |
| :---: | :---: | :---: |
| ![1 step](samples/steps_001.png) | ![8 steps](samples/steps_008.png) | ![50 steps](samples/steps_050.png) |

All grids: [`samples/`](samples/) (1, 2, 4, 8 and 50 steps).

## Reproducing this

```bash
pip install -r requirements.txt

python model.py                                   # forward pass shapes + parameter count
python train.py --smoke_test --ckpt_path /tmp/smoke.pt   # whole training loop on CPU in seconds, no download

python train.py --total_steps 30000 --batch_size 128 --amp --ema_warmup \
    --ckpt_path checkpoints/ckpt.pt
    # the retrained run's recipe; on a 6 GB GPU use --batch_size 32 --grad_accum 4
    # re-running the exact same command resumes automatically

python sample.py --ckpt_path checkpoints/ckpt.pt \
    --steps 1 2 4 8 50 --cfg_scale 1.5 --out_dir outputs/samples

python fid_eval.py --ckpt_path checkpoints/ckpt.pt \
    --steps 1 2 4 8 50 --n_samples 5000

python class_eval.py --ckpt_path checkpoints/ckpt.pt \
    --n_per_class 100 --steps 50 --cfg_scale 1.5
```

The original run cannot be repeated with this code, because the initialization is fixed. All scripts take `--seed` (default 0) and
`--help` lists every option.

The original run's class-conditioning accuracy was measured in a separate notebook that is not in this
repository; `class_eval.py` implements the same protocol (a CNN trained for 5 epochs on real CIFAR-10,
100 samples per class) so new runs can be checked the same way.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 24 CPU tests, no downloads
ruff check . && ruff format --check .
```

The tests cover the model (shapes, parameter count, identity-at-init, patchify round trip, CFG, label
dropout), the sampler (Euler is exact for a constant velocity field), the loss (time direction and target), the LR and EMA
schedules, and a full train → checkpoint → resume → sample run on a tiny model.

## What I'd do with more compute

- Train the fixed model to 150k-300k steps — the checkpoint/resume design already supports this with no
  code changes.
- Full 50k-sample FID protocol instead of the 5k budget used here.
- Sweep CFG scale (currently fixed at 1.5) alongside step count.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | DiT architecture (patchify, adaLN-Zero blocks, timestep/class embedding), named configs, checkpoint loading |
| `rf.py` | Rectified Flow loss + Euler ODE sampler with CFG |
| `data.py` | CIFAR-10 loading, normalization to [-1, 1] |
| `train.py` | Training loop: checkpoint/resume, EMA (optional warmup), mixed precision, cosine LR, smoke-test mode |
| `sample.py` | Comparable sample grids across step counts (fixed noise and labels) |
| `fid_eval.py` | FID swept across step counts |
| `class_eval.py` | Class-conditioning accuracy with a CNN trained on real CIFAR-10 |
| `tests/` | pytest suite (CPU, no downloads), run by GitHub Actions on every push |
| `notebooks/kaggle_run_log.ipynb` | Record of the original Kaggle training run, with the code as it was then |

## References

- Peebles & Xie, _"Scalable Diffusion Models with Transformers"_ (DiT), 2022
- Liu et al., _"Flow Straight and Fast: Learning to Generate and Transfer Data with
  Rectified Flow"_, 2022

## License

[MIT](LICENSE)
