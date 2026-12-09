"""Compare generators using untouched test paths and publish reproducible metrics."""
import json
import time
from pathlib import Path
import numpy as np
from app.model import ASSETS, REGIMES, load_artifacts
from app.scenarios import METHODS, ScenarioEngine, summarize
from scripts.train import prepare

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIOS = {"equal_weight": np.ones(12)/12,
              "technology_tilt": np.array([0,0,0,0,0,.60,0,.20,0,0,.20,0])}


def correlation_error(x, y):
    """Mean absolute off-diagonal daily industry correlation difference."""
    x_corr = np.corrcoef(x.reshape(-1,len(ASSETS)), rowvar=False)
    y_corr = np.corrcoef(y.reshape(-1,len(ASSETS)), rowvar=False)
    return float(np.abs(x_corr-y_corr)[np.triu_indices(len(ASSETS),1)].mean())


def main():
    splits, _ = prepare()
    logs, regimes, dates = splits["test"]
    engine = ScenarioEngine(load_artifacts(ROOT/"data"))
    output = {"test_first_start": int(dates[0]), "test_last_start": int(dates[-1]), "groups": {}}
    for regime, name in enumerate(REGIMES):
        historical = np.expm1(logs[regimes == regime])
        group = {"observations": len(historical), "methods": {}}
        for method in ("observed", *METHODS):
            begin = time.perf_counter()
            paths = historical if method == "observed" else engine.sample(method, regime, 3000, 420)
            item = {"correlation_mae": correlation_error(paths, historical), "portfolios": {}}
            for portfolio, weights in PORTFOLIOS.items():
                summary, contributions, fan = summarize(paths, weights)
                item["portfolios"][portfolio] = {"summary": summary,
                        "contributions": dict(zip(ASSETS, contributions.tolist())),
                        "wealth_fan": fan.tolist()}
            item["sample_and_metrics_ms"] = (time.perf_counter()-begin)*1000
            group["methods"][method] = item
        output["groups"][name] = group
    # Disjoint test windows are a sensitivity check. Stress cells may be sparse.
    disjoint = np.arange(0, len(dates), 63)
    output["disjoint_sensitivity"] = {}
    for regime, name in enumerate(REGIMES):
        sample = np.expm1(logs[disjoint[regimes[disjoint] == regime]])
        item = {"windows": len(sample)}
        if len(sample):
            item["observed_equal_weight"] = summarize(sample, PORTFOLIOS["equal_weight"])[0]
        output["disjoint_sensitivity"][name] = item
    (ROOT/"results"/"evaluation.json").write_text(json.dumps(output, indent=2)+"\n")
    for name, group in output["groups"].items():
        print(name, group["observations"])
        for method, item in group["methods"].items():
            p = item["portfolios"]["equal_weight"]["summary"]
            print(f"  {method:12s} p05={p['p05_return']:+.2%} "
                  f"corr_mae={item['correlation_mae']:.3f} drawdown={p['median_max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
