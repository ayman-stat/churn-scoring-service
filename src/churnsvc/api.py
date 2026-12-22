"""HTTP scoring service.

    uvicorn churnsvc.api:app --port 8000

The model file is read once at start-up from CHURNSVC_MODEL
(default: models/current/model.json). Requests carry features that the
feature job computed; the service does not touch raw transactions.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from churnsvc import __version__
from churnsvc.artifact import LogisticArtifact
from churnsvc.score import band, percentile, top_reasons

MODEL_PATH = Path(os.environ.get("CHURNSVC_MODEL", "models/current/model.json"))
MAX_BATCH = 1000


MONEY = dict(ge=0, le=1e9)


class Customer(BaseModel):
    """Features as built by churnsvc.features.build_snapshot for one customer."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    customer_id: str = Field(min_length=1, max_length=64)
    recency_days: float = Field(ge=0, le=365)
    tenure_days: float = Field(ge=0, le=365)
    orders_90: int = Field(ge=0)
    orders_365: int = Field(ge=1, description="Population: at least one purchase in the last 365 days")
    active_months_365: int = Field(ge=1, le=13)
    spend_90: float = Field(**MONEY)
    spend_365: float = Field(**MONEY)
    spend_prev_90: float = Field(**MONEY)
    avg_order_value_365: float = Field(**MONEY)
    products_365: int = Field(ge=1)
    cancel_share_365: float = Field(ge=0, le=1)
    avg_gap_days: float | None = Field(
        default=None, ge=0, le=365, description="Empty for one-purchase customers"
    )
    last_gap_days: float | None = Field(default=None, ge=0, le=365)

    @model_validator(mode="after")
    def consistent(self) -> Customer:
        """Reject combinations the feature builder can never produce."""
        problems = []
        if self.orders_90 > self.orders_365:
            problems.append("orders_90 cannot exceed orders_365")
        if self.active_months_365 > self.orders_365:
            problems.append("active_months_365 cannot exceed orders_365")
        if self.recency_days > self.tenure_days:
            problems.append("recency_days cannot exceed tenure_days")
        if (self.orders_90 > 0) != (self.recency_days < 90):
            problems.append("orders_90 > 0 exactly when recency_days < 90")
        if max(self.spend_90, self.spend_prev_90) > self.spend_365 + 0.01:
            problems.append("90-day spend cannot exceed spend_365")
        if abs(self.avg_order_value_365 * self.orders_365 - self.spend_365) > 0.01 * max(1.0, self.spend_365):
            problems.append("avg_order_value_365 must equal spend_365 / orders_365")
        gaps = (self.avg_gap_days, self.last_gap_days)
        if self.orders_365 == 1 and any(g is not None for g in gaps):
            problems.append("gap fields must be empty when orders_365 is 1")
        if self.orders_365 > 1 and any(g is None for g in gaps):
            problems.append("gap fields are required when orders_365 is above 1")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ScoreRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


class Score(BaseModel):
    customer_id: str
    churn_probability: float = Field(description="Calibrated probability of no purchase in the next 90 days")
    risk_percentile: float = Field(description="Share of the training population with a lower score, 0-100")
    risk_band: str = Field(description='Relative rank: "top 20%", "next 30%" or "lower 50%"')
    top_reasons: list[str]


class ScoreResponse(BaseModel):
    model_version: str
    scores: list[Score]


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast: a scoring service without a model should not start, so the
    # orchestrator sees the error instead of a healthy-looking container.
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"model file not found: {MODEL_PATH} (set CHURNSVC_MODEL or run `churnsvc train`)")
    state["model"] = LogisticArtifact.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Churn scoring service", version=__version__, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Echo where and why, not the rejected values (which may be NaN and not JSON).
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def _model() -> LogisticArtifact:
    return state["model"]


@app.get("/health")
def health() -> dict:
    art = _model()
    return {"status": "ok", "model_version": art.metadata.get("deploy_date", "unknown")}


@app.get("/model")
def model_info() -> dict:
    art = _model()
    return {"service_version": __version__, **art.metadata, "features": art.features}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    art = _model()
    x = pd.DataFrame([c.model_dump() for c in req.customers])
    x[["avg_gap_days", "last_gap_days"]] = x[["avg_gap_days", "last_gap_days"]].astype(float)
    p = art.predict_proba(x)
    bands = band(p, art.metadata["risk_cutoffs"])
    pct = percentile(art, p)
    reasons = top_reasons(art, x)
    return ScoreResponse(
        model_version=art.metadata.get("deploy_date", "unknown"),
        scores=[
            Score(
                customer_id=c,
                churn_probability=round(float(pi), 4),
                risk_percentile=round(float(q), 1),
                risk_band=b,
                top_reasons=r,
            )
            for c, pi, q, b, r in zip(x["customer_id"], p, pct, bands, reasons, strict=True)
        ],
    )
