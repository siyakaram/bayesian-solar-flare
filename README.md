# Bayesian Inference of a Stochastic Solar Flare Pulse

Hey — welcome! This repo contains a compact, reproducible pipeline to recover physically meaningful solar flare parameters from noisy, signal-dependent observations using a fully Bayesian approach (Metropolis–Hastings MCMC). This README is friendly, conversational, and actionable: it tells you what the project models, why it matters, how to configure your environment, and exactly how to run the code and animations.

If you want the short path: create a venv, install requirements, run `python main.py`, then optionally `python animate.py`. Read on for details, intuition, and troubleshooting tips.

---

## Overview

Solar flare observations are dominated by stochastic plasma fluctuations and signal-dependent detector noise. Under such conditions deterministic curve fitting is statistically invalid and physically misleading.

This project implements a fully Bayesian inference pipeline to recover physically interpretable flare parameters from heavily corrupted time-series data using Markov Chain Monte Carlo (MCMC) sampling. The solution directly addresses:
- Noise heteroscedasticity,
- Numerical instability near zero crossings,
- Uncertainty quantification (via posterior sampling).

These are essential for realistic astrophysical signal recovery.

---

## Physical motivation (intuitive)

Solar flares originate from magnetic reconnection events in the solar corona. Observationally, a flare typically shows three behaviors simultaneously:
- Rapid energy growth from impulsive plasma heating.
- Oscillatory behavior driven by MHD loop oscillations.
- Abrupt shutdown when magnetic energy injection ends.

A valid model should reproduce all three behaviors smoothly (no piecewise switching). The analytical model used here does exactly that with a differentiable envelope and an oscillatory carrier.

---

## Analytical signal model

We model the flare intensity with a single smooth pulse that oscillates:

$$
S(t; A, \tau, \omega) = A \, e^{t} \left[1 - \tanh\big(2(t-\tau)\big)\right] \sin(\omega t)
$$

Parameter interpretation:
- A: intensity scale (proportional to released energy).
- τ: controls timing of the transition between heating and quenching.
- The tanh envelope: smooth but rapid magnetic quenching centered at τ.
- ω: angular frequency of coronal loop oscillations.

This model is fully differentiable and numerically stable — appropriate for stochastic sampling.

---

## Noise & likelihood model

Flare observations have heteroscedastic noise: variance grows (roughly) with signal amplitude and a detector floor exists. We use a simple, robust noise model:

$$
\sigma_i = 0.2 \cdot \max\big(|y_i|,\, 1.0\big)
$$

Why this formulation?
- Prevents likelihood divergence at zero crossings (noise floor).
- Enforces a realistic, non-zero detector noise floor.
- Maintains numerical stability across sampling.

Assuming independent Gaussian noise, the log-likelihood (up to an additive constant) is:

$$
\log \mathcal{L}(A,\tau,\omega) = -\sum_i \left(\frac{y_i - S(t_i;A,\tau,\omega)}{\sigma_i}\right)^2
$$

Implementation note: the pipeline uses the observed-dependent σ_i (computed from y_i) for stable evaluations. Alternatives (model-dependent σ) are possible and commented in the code.

---

## Bayesian framework

Unknown parameter vector:
$$
\theta = (A,\, \tau,\, \omega)
$$

Uniform priors (physically informed):
- 0 < A < 2
- 1 < τ < 10
- 1 < ω < 20

Posterior (unnormalized):
$$
p(\theta \mid y) \propto p(y \mid \theta) \, p(\theta)
$$

The code enforces prior bounds by returning a log-posterior of −∞ outside the allowed ranges.

---

## Inference method & recommended configuration

We use the Metropolis–Hastings MCMC algorithm with a random-walk proposal (per-parameter scales are supported/tunable).

Recommended configuration used in experiments:
- Total iterations: 50,000
- Burn-in: 20% (default here; configurable)
- Typical acceptance rate: 25–35% (tune `proposal-scale` to reach this)
- Convergence checks: trace plots, log-posterior stationarity, inspection of marginal histograms

The code prints acceptance rate and saves trace/posterior diagnostics so you can verify mixing.

---

## Outputs & validation (what you get)

By default the pipeline writes these into `results/`:

- `trace.png` — trace plots for A, τ, ω and the log-posterior (mixing & convergence).
- `posterior.png` — marginal posterior histograms / KDEs with medians and 95% credible intervals.
- `reconstruction.png` — posterior predictive median and credible bands over the data.
- `reconstruction.gif` — optional animation of posterior predictive realizations evolving in time.
- `chain.npy` / `chain_postburn.npy` — saved MCMC chains (if enabled).
- `summary.txt` or CSV — MAP, medians, and credible intervals.

These outputs let you check that inference is stable under heavy stochastic corruption, and that parameter uncertainty is properly quantified.

---

## Why this is a simulation (not just a fit)

This project simulates several aspects of the measurement and inference process:
- A stochastic physical measurement process (data + heteroscedastic noise).
- A probabilistic inverse problem solved with full Bayesian inference.
- Parameter uncertainty propagation via MCMC samples.
- Posterior predictive behavior through repeated randomized light-curve draws.

The result is a statistically valid reconstruction, not merely a deterministic best-fit curve.

---

## Repository structure

```text
## Repository structure

```text
bayesian-solar-flare/              
├── README.md
│
├── Documents/            # Data + helper script
    ├── Main.py           # Full MCMC + plots + GIF
│   ├── csvfilecreator.py # Builds flare_data.csv from flare_raw.txt
│   ├── flare_data.csv    # Cleaned data used by main.py
│   ├── flare_raw.txt     # Original raw data
│   └── requirements.txt  # Python dependencies
│
├── Results/              # Generated figures and animation
│   ├── flare_simulation.gif
│   ├── plot1.jpeg        # Trace plots
│   ├── plot2.jpeg        # Posterior histograms
│   ├── plot3.jpeg        # Posterior predictive reconstruction
│   └── plot4.jpeg        # Additional visualization
│
└── Report/
    └── Report on Bayesian Recovery.pdf  # Final written report

```

---

## Quick run (the short path)

1. Clone the repo and cd into it:
```bash
git clone https://github.com/<your-org>/bayesian-solar-flare.git
cd bayesian-solar-flare
```

2. Create & activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows PowerShell
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run inference:
```bash
python main.py --data data.csv --iters 50000 --burn 0.2 --seed 42 --outdir results/
```

5. (Optional) Generate animation:
```bash
python animate.py --chain results/chain_postburn.npy --out results/reconstruction.gif
```

---

## Command-line options (examples)

Typical flags supported (see `python main.py --help` in the repo):
- `--data` : path to CSV with `t,y` columns (default: `data.csv`).
- `--iters` : total MCMC iterations (default: 50000).
- `--burn` : fraction or integer to discard as burn-in (e.g., 0.2 or 10000).
- `--proposal-scale` : proposal multiplier for random-walk steps.
- `--seed` : RNG seed for reproducibility.
- `--outdir` : output directory for plots and chain files.
- `--save-chain` : path to save full chain as .npy or .csv.
- `--no-gif` : skip GIF creation to speed debugging runs.

A recommended quick debug:
```bash
python main.py --data data.csv --iters 5000 --burn 0.2 --proposal-scale 0.02 --seed 1 --outdir results/debug/
```

---

## Software & tools used

All simulations and analysis were performed using open-source scientific Python tools:

- Python 3.x — https://www.python.org/
- NumPy — https://numpy.org/
- Pandas — https://pandas.pydata.org/
- Matplotlib — https://matplotlib.org/
- Matplotlib Animation (FuncAnimation) — https://matplotlib.org/stable/api/animation_api.html
- Pillow — https://python-pillow.org/
- LaTeX / Overleaf — https://www.overleaf.com/ (used for report typesetting; not required to run code)

A minimal `requirements.txt` (example) you can use:
```text
numpy
pandas
matplotlib
pillow

```

Pin exact versions for archival runs with:
```bash
pip freeze > requirements.lock
```

---

## Verify your environment (quick checks)

```bash
python --version
python -c "import numpy, pandas, matplotlib, PIL; print('numpy', numpy.__version__,'pandas', pandas.__version__, 'matplotlib', matplotlib.__version__, 'Pillow', PIL.__version__)"
```

If imports fail, ensure your virtual environment is activated and reinstall dependencies.

---

## Tuning & troubleshooting (practical)

- Acceptance rate low (< ~0.25): decrease `proposal-scale` or use smaller per-parameter proposals.
- Acceptance rate high (> ~0.4): increase `proposal-scale` to explore more effectively.
- Burn-in: we recommend 20% by default for planned runs (inspect trace — you may want 20–50% depending on mixing).
- ω (frequency) poorly mixed: try reparameterizing (e.g., `log(ω)`) or per-parameter adaptive steps.
- Numerical issues near zeros: ensure noise floor (σ_i >= floor) is enforced.
- If posterior piles at prior edges: broaden priors if physically justified.

Advanced ideas:
- Replace MH with adaptive Metropolis or HMC/NUTS (via PyMC, NumPyro) for higher efficiency.
- Hierarchical modeling of σ_i if detector calibration is uncertain.

---

## Team & contributions

- Aaryan Raj Gond — physical modeling, analytical signal design, Bayesian formulation, MCMC implementation, report writing.
- Priyanshu Kumar — noise model design, numerical stability analysis, diagnostics, plotting, and validation.

Contributions welcome. Open an issue or a PR with improvements or new features.

---

## Reproducibility checklist

Before publishing or sharing results, include:
- `results/` folder with images, chain files, and GIFs.
- `run_info.json` containing the exact command, `python --version`, and `requirements.lock`.
- `requirements.lock` produced by `pip freeze`.

A minimal `run_info.json` example:
```json
{
  "command": "python main.py --data data.csv --iters 50000 --burn 0.2 --seed 42",
  "python_version": "3.10.x",
  "requirements_lock": "requirements.lock",
  "seed": 42
}
```

---

## Contact & next steps

Questions, feature requests, or want additions (notebooks, a `setup.sh`, or pinned `requirements.txt`)? Open a GitHub issue or email aaryanrajgond@gmail.com.