# Generative Market Stress Lab

A conditional variational autoencoder generates 63 trading sessions of joint daily returns for 12 US industry portfolios. Compare the generated paths with historical block resampling and an IID daily multivariate Gaussian. The API returns the distribution of portfolio returns, drawdowns, and exact industry contributions in the worst simulated 5% of paths.

## Run the grading container

```sh
docker build -t market-stress-lab .
docker run --rm -p 8000:8000 market-stress-lab
```

Open http://localhost:8000/docs for interactive requests, or use:

```sh
curl -s http://localhost:8000/health
curl -s http://localhost:8000/catalog
curl -s http://localhost:8000/simulate \
  -H 'Content-Type: application/json' \
  -d '{"weights":{"BusEq":0.6,"Money":0.2,"Utils":0.2},"regime":"selloff","method":"cvae","simulations":1000,"seed":420,"example_paths":0}'
```

No GPU, API credential or runtime network download is needed. Supported methods are `cvae` (calibrated), `cvae_raw`, `historical` and `gaussian`. Weights are long-only and must sum to one. Results use decimal returns. Wealth starts at 1. A fifth-percentile return of −0.10 represents a 10% terminal loss. The sum of `tail_contribution` equals the mean terminal return in the worst 5% simulated paths. Fan-chart points are marginal percentiles at each session.

## Data and reproduction

The pinned October 2026 Kenneth French Data Library archives are in `data/`. Their hashes, period split, regime threshold, and window counts are in `data/metadata.json`. The first value-weighted daily table in the industry archive is aligned by date with the daily total market return, reconstructed as Mkt-RF + RF. Original sources:

- [12 Industry Portfolios daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip)
- [Fama–French daily research factors archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip)
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/data_library.html)

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m scripts.train
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests
```

The regime is measured before the simulation window opens. A trailing 21-session market loss of 5% or more takes precedence. Otherwise, annualized trailing volatility at or above the training sample's 80th percentile is classified as high volatility. Remaining origins are normal. The outcome is the next 63 sessions. Training runs on 1980–2012, validation on 2013–2016, and evaluation on 2017–2024. Path outcomes stay inside each split. The evaluation contains overlapping windows and includes a separate sensitivity check using disjoint test windows. The archives are a revised historical snapshot, so the experiment is a chronological retrospective comparison.

`app/model.py` contains the NumPy VAE, Adam training, and decoder. `app/scenarios.py` contains the calibration, baselines and portfolio accounting. `app/main.py` serves the FastAPI endpoints. `results/evaluation.json` records all held-out metrics. `docs/` contains the proposal and report.

The source returns represent research portfolios. Simulation assumes daily rebalancing without trading costs. Model output supports scenario comparison under stated assumptions. Use observed historical outcomes and the baseline comparison to judge the reliability of any result.
