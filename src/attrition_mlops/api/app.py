import json
import os
import pathlib
import sqlite3
import time
import uuid
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from litestar import Litestar, get, post
from litestar.contrib.jinja import JinjaTemplateEngine
from litestar.enums import RequestEncodingType
from litestar.openapi.config import OpenAPIConfig
from litestar.openapi.plugins import ScalarRenderPlugin, SwaggerRenderPlugin
from litestar.params import Body
from litestar.response import Template
from litestar.template.config import TemplateConfig
from pydantic import BaseModel, Field

from attrition_mlops.contract import NUMERIC
from attrition_mlops.export_onnx import get_contract_hash
from attrition_mlops.train import CATEGORICAL_COLS

MODEL_DIR = pathlib.Path(os.getenv("MODEL_DIR", "models"))
DB_PATH = pathlib.Path(os.getenv("PREDICTIONS_DB_PATH", "data/predictions.db"))
TEMPLATES_DIR = pathlib.Path(__file__).parent / "templates"

ORT_SESSION: ort.InferenceSession | None = None
CHAMPION_META: dict | None = None


class EmployeeFeatures(BaseModel):
    age: float = Field(34, ge=18, le=100)
    job_level: float = Field(2, ge=1, le=10)
    monthly_income: float = Field(6500, ge=0, le=100000)
    stock_option_level: float = Field(1, ge=0, le=5)
    salary_hike_pct: float = Field(14.0, ge=0, le=100)
    years_at_company: float = Field(4.0, ge=0, le=60)
    total_working_years: float = Field(9.0, ge=0, le=65)
    years_since_promotion: float = Field(1.0, ge=0, le=60)
    num_prior_companies: float = Field(2, ge=0, le=30)
    commute_minutes: float = Field(25, ge=0, le=240)
    overtime_hours_per_week: float = Field(8.0, ge=0, le=80)
    business_travel_days_per_year: float = Field(10, ge=0, le=365)
    training_hours: float = Field(20, ge=0, le=500)
    manager_support_score: float = Field(6.5, ge=0, le=10)
    burnout_score: float = Field(4.5, ge=0, le=10)
    engagement_score: float = Field(7.0, ge=0, le=10)
    work_life_balance_score: float = Field(6.5, ge=0, le=10)
    performance_rating: float = Field(3.5, ge=0, le=5)
    last_review_score: float = Field(7.5, ge=0, le=10)
    perceived_ai_job_risk: float = Field(4.0, ge=0, le=10)
    gender: Literal["Female", "Male", "Non-binary", "Prefer not to say"] = "Female"
    marital_status: Literal["Divorced", "Married", "Single"] = "Married"
    education_level: Literal["Bachelors", "High School", "Masters", "PhD"] = "Masters"
    department: Literal[
        "Customer Support",
        "Engineering",
        "Finance",
        "Human Resources",
        "Marketing",
        "Operations",
        "Research & Development",
        "Sales",
    ] = "Engineering"
    job_role: str = "Software Engineer"
    work_mode: Literal["Hybrid", "Onsite", "Remote"] = "Hybrid"
    uses_ai_tools_at_work: bool = True


class PredictionResponse(BaseModel):
    request_id: str
    attrition_probability: float
    risk_level: str
    model_version: int
    contract_hash: str
    latency_ms: float


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                request_id TEXT PRIMARY KEY,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                department TEXT,
                job_role TEXT,
                overtime_hours REAL,
                burnout_score REAL,
                probability REAL,
                risk_level TEXT,
                model_version INTEGER,
                contract_hash TEXT,
                latency_ms REAL
            )
            """
        )


def log_prediction(record: dict) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                request_id, department, job_role, overtime_hours, burnout_score,
                probability, risk_level, model_version, contract_hash, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["request_id"],
                record["department"],
                record["job_role"],
                record["overtime_hours"],
                record["burnout_score"],
                record["probability"],
                record["risk_level"],
                record["model_version"],
                record["contract_hash"],
                record["latency_ms"],
            ),
        )


def fetch_logs(limit: int = 10) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def load_champion() -> tuple[ort.InferenceSession, dict]:
    meta = json.loads((MODEL_DIR / "champion_meta.json").read_text())
    onnx_path = meta["onnx_path"].replace("\\", "/")
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return session, meta


def get_champion() -> tuple[ort.InferenceSession, dict]:
    global ORT_SESSION, CHAMPION_META
    if ORT_SESSION is None or CHAMPION_META is None:
        ORT_SESSION, CHAMPION_META = load_champion()
    return ORT_SESSION, CHAMPION_META


def run_inference(features: EmployeeFeatures) -> PredictionResponse:
    start = time.perf_counter()
    req_id = str(uuid.uuid4())
    payload = features.model_dump()

    onnx_inputs = {}
    for col in NUMERIC:
        onnx_inputs[col] = np.array([[payload[col]]], dtype=np.float32)
    for col in CATEGORICAL_COLS:
        onnx_inputs[col] = np.array([[str(payload[col])]], dtype=object)

    session, meta = get_champion()
    outputs = session.run(None, onnx_inputs)
    prob = round(float(outputs[1][0, 1]), 4)
    risk = "High" if prob >= 0.5 else ("Medium" if prob >= 0.25 else "Low")
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    log_prediction(
        {
            "request_id": req_id,
            "department": payload["department"],
            "job_role": payload["job_role"],
            "overtime_hours": payload["overtime_hours_per_week"],
            "burnout_score": payload["burnout_score"],
            "probability": prob,
            "risk_level": risk,
            "model_version": meta["version"],
            "contract_hash": meta["contract_hash"],
            "latency_ms": latency_ms,
        }
    )

    return PredictionResponse(
        request_id=req_id,
        attrition_probability=prob,
        risk_level=risk,
        model_version=meta["version"],
        contract_hash=meta["contract_hash"],
        latency_ms=latency_ms,
    )


@get("/")
async def index() -> Template:
    _, meta = get_champion()
    return Template(
        template_name="index.html",
        context={"meta": meta, "logs": fetch_logs(10)},
    )


@post("/ui/predict")
async def ui_predict(
    data: Annotated[dict, Body(media_type=RequestEncodingType.URL_ENCODED)],
) -> Template:
    data["uses_ai_tools_at_work"] = "uses_ai_tools_at_work" in data
    features = EmployeeFeatures(**data)
    res = run_inference(features)
    return Template(
        template_name="partials/result.html",
        context={"res": res, "logs": fetch_logs(10)},
    )


@get("/health")
async def health() -> dict:
    _, meta = get_champion()
    current_hash = get_contract_hash()
    return {
        "status": "ok",
        "model_version": meta["version"],
        "contract_hash": meta["contract_hash"],
        "contract_in_sync": current_hash == meta["contract_hash"],
    }


@get("/model-info")
async def model_info() -> dict:
    _, meta = get_champion()
    return meta


@post("/predict")
async def predict(data: EmployeeFeatures) -> PredictionResponse:
    return run_inference(data)


@get("/logs")
async def recent_logs(limit: int = 10) -> list[dict]:
    return fetch_logs(limit)


app = Litestar(
    route_handlers=[index, ui_predict, health, model_info, predict, recent_logs],
    on_startup=[init_db],
    template_config=TemplateConfig(
        directory=TEMPLATES_DIR,
        engine=JinjaTemplateEngine,
    ),
    openapi_config=OpenAPIConfig(
        title="AttritionOps API",
        version="1.0.0",
        render_plugins=[ScalarRenderPlugin(), SwaggerRenderPlugin()],
    ),
)