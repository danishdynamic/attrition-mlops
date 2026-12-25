import numpy as np
import pytest

import attrition_mlops.api.app as api_module


class FakeONNXSession:
    def run(self, output_names, inputs):
        # Fake prediction: 80% probability of attrition
        return [
            np.array([1]),
            np.array([[0.2, 0.8]], dtype=np.float32),
        ]


@pytest.fixture(autouse=True)
def isolate_test_db(tmp_path, monkeypatch):
    """Redirect API SQLite writes to a temporary database."""
    test_db = tmp_path / "test_predictions.db"
    monkeypatch.setattr(api_module, "DB_PATH", test_db)
    api_module.init_db()
    yield test_db


@pytest.fixture(autouse=True)
def mock_champion(monkeypatch):
    """Prevent tests from requiring real ONNX model artifacts."""
    monkeypatch.setattr(
        api_module,
        "ORT_SESSION",
        FakeONNXSession(),
    )

    monkeypatch.setattr(
        api_module,
        "CHAMPION_META",
        {
            "version": 2,
            "contract_hash": api_module.get_contract_hash(),
            "onnx_path": "fake_model.onnx",
        },
    )