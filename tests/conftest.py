import pytest

import attrition_mlops.api.app as api_module


@pytest.fixture(autouse=True)
def isolate_test_db(tmp_path, monkeypatch):
    """Redirects all API SQLite writes during tests to a temporary database."""
    test_db = tmp_path / "test_predictions.db"
    monkeypatch.setattr(api_module, "DB_PATH", test_db)
    api_module.init_db()
    yield test_db
