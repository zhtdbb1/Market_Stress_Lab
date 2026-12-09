"""FastAPI entry point. All inference runs locally against bundled artifacts."""
import json
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat
from .model import ASSETS, REGIMES, HORIZON, load_artifacts
from .scenarios import ScenarioEngine, summarize

DATA = Path(__file__).resolve().parents[1] / "data"
engine = ScenarioEngine(load_artifacts(DATA))
metadata = json.loads((DATA / "metadata.json").read_text())
app = FastAPI(title="Generative Market Stress Lab", version="1.0.0",
              description="Compare simulated 63-session paths under an observed starting regime.")


class SimulationRequest(BaseModel):
    """Specify long-only weights, a starting regime and a reproducible sample."""
    weights: dict[str, FiniteFloat] = Field(
        examples=[{"BusEq": .5, "Money": .25, "Utils": .25}])
    regime: Literal["normal", "high_volatility", "selloff"] = "selloff"
    method: Literal["cvae", "cvae_raw", "historical", "gaussian"] = "cvae"
    simulations: Annotated[int, Field(ge=100, le=5000)] = 1000
    seed: Annotated[int, Field(ge=0, le=2**32-1)] = 420
    example_paths: Annotated[int, Field(ge=0, le=20)] = 3


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "horizon_sessions": HORIZON}


@app.get("/catalog")
def catalog():
    return {"assets": ASSETS, "regimes": REGIMES, **metadata}


@app.post("/simulate")
def simulate(request: SimulationRequest):
    if not request.weights or set(request.weights) - set(ASSETS):
        raise HTTPException(422, "Supply weights keyed by known industry codes from /catalog")
    weights = [request.weights.get(asset, 0.0) for asset in ASSETS]
    if min(weights) < 0 or not np.isclose(sum(weights), 1, atol=1e-8, rtol=0):
        raise HTTPException(422, "Long-only weights must sum to 1")
    returns = engine.sample(request.method, REGIMES.index(request.regime),
                            request.simulations, request.seed)
    summary, contributions, fan = summarize(returns, weights)
    return {
        "method": request.method, "regime": request.regime,
        "horizon_sessions": HORIZON, "simulations": request.simulations,
        "seed": request.seed, "return_units": "decimal",
        "summary": summary, "tail_contribution": dict(zip(ASSETS, contributions.tolist())),
        "wealth_fan": dict(zip(("p05", "p50", "p95"), fan.tolist())),
        "example_asset_returns": returns[:request.example_paths].tolist(),
        "asset_order": ASSETS,
    }
