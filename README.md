# PA-BSI: Privacy-Aware Split Inference at the Wireless Edge

Code and results for the paper

> A. Morteza, F. Z. Safaeipour, M. Hashemi, and J. Chakareski, "Privacy-Aware Split Inference at the Wireless Edge." A preliminary version was submitted to IEEE ICC 2027.

A mobile device runs the first layers of a neural network (VGG19), adds Gaussian noise to the
intermediate features, and sends them over a wireless link to an edge server that runs the
remaining layers. PA-BSI jointly selects the **split point** `l`, the **transmit power** `P_t`
and the **noise standard deviation** `sigma`. It maximizes classification accuracy subject to
an energy budget, an inference deadline and a privacy budget.

* **Mechanism:** `Y_l = clip_{C_l}(Z_l) + sigma * N`, with `C_l = c0 * sqrt(d_l)`.
* **Privacy constraint:** `B_priv(sigma) = 0.5 * log2(1 + c0^2 / sigma^2) <= eps_bar`. Here
  `B_priv` upper-bounds the mutual information between the input and the transmitted
  features per feature element. It is not a differential-privacy guarantee.
* **Optimizer:** Bayesian optimization (Gaussian-process surrogate) with a privacy penalty in
  the acquisition function. The initial design is one point per split point at the smallest
  admissible noise level.
* **Baseline:** BSI, the non-private Bayes-Split-Edge method, which is the `sigma = 0` case.

## Repository layout

| Path | What it is |
| --- | --- |
| `pa_bsi.py` | Full pipeline: profiling, cost model, PA-BSI and all baselines, budget sweep, reliability over seeds, reconstruction attack. Writes every table and figure of the paper. |
| `fix_results.py` | Re-runs only the experiments added in the journal revision (see below). Reuses the setup of `pa_bsi.py` and the published accuracy tables. |
| `results/v18/` | Published results: the tables behind the paper and the cached accuracy tables (`accuracy_profile*.csv`, `cache_meta_*.json`) that let new runs skip the 4.5 h profiling. |
| `scripts/` | `setup_env.sh` (virtual environment), `run_fixes.sh`, `run_full.sh`. |

## Requirements

* Linux with an NVIDIA GPU (8 GB or more free). The published results used an RTX A5000.
  The optimizer stage of `fix_results.py` also runs on CPU.
* Python 3.10 or newer and `git`.
* Network access to `download.pytorch.org` (VGG19 weights), `github.com` (the mMobile channel
  data, cloned automatically) and `www.kaggle.com` (ImageNet-Mini through `kagglehub`).
* A Kaggle API token for ImageNet-Mini, in `~/.kaggle/kaggle.json` or in the variables
  `KAGGLE_USERNAME` and `KAGGLE_KEY`. Without it the code falls back to Imagenette. The cached
  accuracy tables then no longer match, and `fix_results.py` stops with an error.

## Quick start

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
bash scripts/setup_env.sh          # creates .venv and installs requirements.txt
source .venv/bin/activate
tmux new -s pabsi                  # keeps the run alive if SSH drops
export CUDA_VISIBLE_DEVICES=0      # pick an idle GPU (see nvidia-smi)
bash scripts/run_fixes.sh          # revision experiments, under 1 h
```

## Revision experiments (`fix_results.py`)

```bash
python fix_results.py --smoke              # 5-minute check that everything runs
python fix_results.py --stage optimizer    # CPU is enough, about 25 min
python fix_results.py --stage attack       # needs the GPU
python fix_results.py --stage all          # both (default)
```

Outputs are written to `results/fixes/`:

| File | Content |
| --- | --- |
| `optimizer_per_seed.csv` | PA-BSI and Basic-BO over 10 seeds and BSI once. Records the best configuration, the feasible initial-design points and the first evaluation that reaches the exhaustive optimum. |
| `reliability_check.csv` | Success rate, mean best accuracy and mean evaluations to the optimum, next to the published values (`T11`). |
| `profiling_cost.csv` | Distinct accuracy-table entries each method touches. This is the number of network evaluations that an implementation computing accuracy on demand, with caching, would need. |
| `table3_matched.csv` | Table III with matched operating points. Accuracy and reconstruction quality are measured at the same split point and noise level, both at `sigma_min` and at the grid value PA-BSI uses. |
| `fix_summary.json` | All of the above in one file. |

## Full pipeline (`pa_bsi.py`)

```bash
bash scripts/run_full.sh                         # reuses the cached accuracy tables
PROFILE_FROM_SCRATCH=1 bash scripts/run_full.sh  # recomputes them (adds about 4.5 h)
```

Each run writes to `results/run_<date>/`. The script first checks the GPU, the disk, the network
and the packages, and stops within seconds if something would break the run.

## Notes on the setup

* Accuracy is profiled on 1,000 ImageNet-Mini validation images. The profile covers 37 split
  points, 16 noise values (`0` and 15 values from `0.30` to `2.0`) and 6 drop rates, three noise
  draws each. During the search, every evaluation is a query of this table. The reported
  evaluation counts therefore measure search effort, not the cost of profiling.
* The channel gain comes from the mMobile measurements and is calibrated to the operating
  point of the original BSI paper (`-99.4 dB`). One gain is used for all results.
* The labels in `results/v18/` were renamed from the project's earlier name (BSE) to BSI.
  No numbers were changed.

## License

MIT. See `LICENSE`.
