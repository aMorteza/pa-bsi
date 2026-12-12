# PA-BSI: Privacy-Aware Split Inference at the Wireless Edge

Code and results for the paper

> A. Morteza, F. Z. Safaeipour, M. Hashemi, and J. Chakareski, "Privacy-Aware Split Inference at the Wireless Edge." A preliminary version was submitted to IEEE ICC 2027.

<p align="center"><img src="docs/motivation.png" width="640" alt="Split inference with a privacy mechanism on the mobile device"></p>

## Motivation

Mobile devices such as smartphones, cameras and VR headsets increasingly run deep neural
networks on what they capture. Running the whole network on the device drains the battery and
misses deadlines. Sending raw images to an edge server exposes them. **Split inference** sits
in between: the device runs the first layers and sends the intermediate features to the server,
which runs the rest.

The features are not private, though. An honest-but-curious server can train a network that
inverts them. At our default split point, it recovers the input image with an SSIM of 0.95
from features sent without protection. Adding noise to the features limits what they reveal,
but noise also costs accuracy. Where the network is split, and how much power the device
spends to transmit, also change how much computation, energy and delay the device pays.
These three choices interact, so they have to be made together.

## Problem

<p align="center"><img src="docs/system_model.png" width="820" alt="System model and problem formulation"></p>

The device computes the features `Z_l` of the first `l` layers of VGG19, clips them to a radius
`C_l = c0 * sqrt(d_l)`, adds Gaussian noise, and transmits

```
Y_l = clip(Z_l) + sigma * N        at power P_t over a channel with gain h.
```

Features that miss the deadline are zero-filled at the server. PA-BSI chooses the configuration
`a = (P_t, l, sigma)` to

```
maximize    U(a)                       classification accuracy
subject to  E(a, h)     <= E_max       device energy            (5 J)
            tau(a, h)   <= tau_max     end-to-end delay         (5 s)
            B_priv(sigma) <= eps_bar   privacy budget           (1 bit per feature element)
```

where `B_priv(sigma) = 0.5 * log2(1 + c0^2 / sigma^2)`. We prove that `B_priv` upper-bounds the
mutual information between the input and the transmitted features, per feature element:
`I(X; Y_l) / d_l <= B_priv(sigma)`. Because this bound is in closed form, the privacy constraint
needs no attack model or mutual-information estimate. It fixes a minimum noise level,
`sigma_min = c0 / sqrt(2^(2 eps_bar) - 1)`, that is the same at every split point.

The accuracy `U(a)` has no closed form, and the search space has 576,608 configurations
(37 split points × 16 noise levels × 974 transmit powers). PA-BSI therefore uses Bayesian
optimization. It starts with one point per split point at the smallest admissible noise level
and adds a privacy penalty to the acquisition function of BSI, the non-private method it
extends. BSI is the `sigma = 0` case.

## Results

All numbers come from VGG19 on 1,000 ImageNet-Mini validation images with a privacy budget of
1 bit per feature element. Published tables: [`results/v18/`](results/v18). Revision experiments:
[`results/revision/`](results/revision).

### PA-BSI finds the optimum with 100 evaluations

| Method | Split point | P_t (W) | sigma | Accuracy | Energy (J) | Delay (s) | Evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BSI, no privacy | 4 | 0.161 | 0 | 70.30% | 0.84 | 4.25 | 100 |
| **PA-BSI** | **6** | **0.338** | **0.664** | **69.77%** | 1.48 | 4.62 | **100** |
| Exhaustive search | 6 | 0.250 | 0.664 | 69.77% | 1.38 | 5.00 | 576,608 |
| Privacy-unaware split + minimum noise | 0 | 0.396 | 0.664 | 65.13% | 1.39 | 5.00 | — |

* **Privacy costs 0.53 percentage points of accuracy.** PA-BSI matches exhaustive search with
  more than three orders of magnitude fewer evaluations.
* **Choosing the split point jointly with the noise matters.** Adding the same minimum noise at
  the split point chosen without privacy gives 65.13%, 4.64 points below PA-BSI. PA-BSI moves
  the split to split point 6, where the features tolerate the noise better.

### Reliability over 10 seeds (budget of 100 evaluations)

| Method | Reaches the optimum | Mean best accuracy | Mean evaluations to the optimum |
| --- | ---: | ---: | ---: |
| **PA-BSI** | **90%** | **69.58%** | **14.7** |
| Basic-BO (same initial design) | 90% | 69.56% | 19.3 |
| RL (PPO) | 40% | 68.37% | 33.2 |
| CMA-ES | 40% | 64.26% | 66.0 |
| Random search | 14% | 67.34% | 63.1 |

Basic-BO, which uses the same initial design, is almost as reliable. Most of the gain therefore
comes from starting the search at the minimum noise level.

### Network runs if accuracy is computed on demand

Each evaluation above is a lookup in a precomputed accuracy table. If accuracy were instead
computed only when queried, and each result stored, the cost of a method is the number of
distinct table entries it reads:

| Method | Distinct entries (network runs) |
| --- | ---: |
| **PA-BSI** | **49** (39–59 over the seeds) |
| Basic-BO | 56 |
| Random search | 93 |
| Exhaustive search | 1,376 |

PA-BSI would need about 28 times fewer network runs than exhaustive search.

### Privacy budget versus reconstruction

<p align="center"><img src="docs/budget_curves.png" width="820" alt="Accuracy, split point and noise versus the privacy budget"></p>

Tightening the budget raises the minimum noise and lowers accuracy (left). PA-BSI tracks exhaustive
search across budgets by moving the split point (middle) and adjusting the noise (right).

A reconstruction attacker that knows the architecture, the split point and the noise level was
trained on 4,000 of its own images and tested on 500 others. Accuracy and reconstruction quality are measured at the same
split point (6) and noise level:

| Budget (bits per element) | sigma | Accuracy | SSIM | PSNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| No noise | 0 | 70.30% | 0.954 | 29.07 |
| 2 | 0.258 | 69.80% | 0.916 | 27.62 |
| 1 | 0.577 | 69.90% | 0.856 | 25.91 |
| 1, PA-BSI configuration | 0.664 | 69.77% | 0.840 | 25.49 |
| 0.5 | 1.000 | 66.77% | 0.782 | 23.92 |

<p align="center"><img src="docs/attack_reconstructions.png" width="560" alt="Attacker reconstructions without noise and at the PA-BSI configuration"></p>

**Limitation.** The noise visibly degrades the reconstructions, but objects and printed text
remain recognizable at noise levels that keep accuracy high. Making the reconstructions
unrecognizable takes far more noise: at `sigma = 2.68` the SSIM falls to 0.578, but accuracy
falls to 9.7%. The guarantee here is a bound on mutual information, not a differential-privacy
guarantee, and no setting we tested both hides the content and keeps the classifier useful.

## Repository layout

| Path | What it is |
| --- | --- |
| `pa_bsi.py` | Full pipeline: profiling, cost model, PA-BSI and all baselines, budget sweep, reliability over seeds, reconstruction attack. Writes every table and figure. |
| `fix_results.py` | Re-runs only the revision experiments. Reuses the setup of `pa_bsi.py` and the published accuracy tables. |
| `results/v18/` | Published results and the cached accuracy tables (`accuracy_profile*.csv`, `cache_meta_*.json`) that let new runs skip the 4.5 h profiling. |
| `results/revision/` | Revision experiments: matched Table III, reliability check, on-demand cost. |
| `scripts/` | `setup_env.sh` (virtual environment), `run_fixes.sh`, `run_full.sh`. |
| `docs/` | Figures used in this README. |

## Requirements

* Linux with an NVIDIA GPU (8 GB or more free) and a driver for CUDA 12.8 or newer. The results
  used an RTX A5000. The optimizer stage of `fix_results.py` also runs on CPU.
* Python 3.10 or newer and `git`.
* Network access to `download.pytorch.org` (VGG19 weights), `github.com` (the mMobile channel
  data, cloned automatically) and `www.kaggle.com` (ImageNet-Mini through `kagglehub`).
* For a fresh download of ImageNet-Mini, a Kaggle API token in `~/.kaggle/kaggle.json`. Without
  it the code falls back to Imagenette, the cached accuracy tables no longer match, and
  `fix_results.py` stops with an error.

## Quick start

```bash
git clone https://github.com/aMorteza/pa-bsi.git
cd pa-bsi
bash scripts/setup_env.sh          # creates .venv and installs requirements.txt
source .venv/bin/activate
tmux new -s pabsi                  # keeps the run alive if SSH drops
export CUDA_VISIBLE_DEVICES=0      # an idle GPU (see nvidia-smi)
python fix_results.py --smoke      # 5-minute check
bash scripts/run_fixes.sh          # revision experiments, about 1 h
```

### Revision experiments (`fix_results.py`)

```bash
python fix_results.py --stage optimizer    # CPU is enough, about 25 min
python fix_results.py --stage attack       # GPU, about 40 min on an RTX A5000
python fix_results.py --stage all          # both (default)
```

Outputs go to `results/fixes/`: `optimizer_per_seed.csv`, `reliability_check.csv` (next to the
published values), `profiling_cost.csv`, `table3_matched.csv` and `fix_summary.json`.

### Full pipeline (`pa_bsi.py`)

```bash
bash scripts/run_full.sh                         # reuses the cached accuracy tables
PROFILE_FROM_SCRATCH=1 bash scripts/run_full.sh  # recomputes them (adds about 4.5 h)
```

Each run writes to `results/run_<date>/`. The script first checks the GPU, the disk, the network
and the packages, and stops within seconds if something would break the run.

## Notes on the setup

* Accuracy is profiled for 37 split points, 16 noise values (`0` and 15 values from `0.30` to
  `2.0`) and 6 drop rates, with three noise draws each. During the search, every evaluation is a
  query of this table.
* The channel gain comes from the mMobile measurements, calibrated to the operating point of the
  original BSI paper (`-99.4 dB`). One gain is used for all results.
* The labels in `results/v18/` were renamed from the project's earlier name (BSE) to BSI. No
  numbers were changed.

## License

MIT. See `LICENSE`.
