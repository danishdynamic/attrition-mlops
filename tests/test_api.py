from litestar.testing import TestClient

from attrition_mlops.api.app import app


def test_health_and_predict():
    with TestClient(app=app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"
        assert health_res.json()["contract_in_sync"] is True

        pred_res = client.post(
            "/predict",
            json={"overtime_hours_per_week": 28.0, "burnout_score": 8.5},
        )
        assert pred_res.status_code == 201
        body = pred_res.json()
        assert 0.0 <= body["attrition_probability"] <= 1.0
        assert body["model_version"] == 2
        assert "request_id" in body
