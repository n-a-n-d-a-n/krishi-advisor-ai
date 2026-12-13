from contextlib import closing
import datetime

import pytest

import ai_engine
import database


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(ai_engine, "MODELS_DIR", str(tmp_path))
    import app
    database.init_db()
    database.seed_price_history()
    return app.app.test_client()


def test_bootstrap_has_no_sample_accounts(client):
    assert len(client.get("/api/crops").get_json()) == 30
    with closing(database.get_db()) as db:
        for table in ("users", "sales", "predictions", "stock"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM price_history").fetchone()[0] == 1440


BASE = {"crop_name": "Onion", "quantity": 100, "current_price": 10,
        "transport_cost": 0, "storage_cost": 0, "production_cost": 4}


@pytest.mark.parametrize("field,value", [
    ("crop_name", "oni"), ("crop_name", "unknown"), ("quantity", 0),
    ("quantity", True), ("quantity", "NaN"), ("current_price", "inf"),
    ("transport_cost", -2), ("production_cost", None), ("storage_cost", -1),
    ("temperature", "unknown"), ("past_price_2", "bad"),
])
def test_reject_invalid_scenario(client, field, value):
    response = client.post("/api/predict", json={**BASE, field: value})
    assert response.status_code == 400
    assert "error" in response.get_json()


@pytest.mark.parametrize("encoding", ["data", "json"])
def test_zero_costs_and_partial_storage(client, encoding, monkeypatch):
    def forecasts(crop, crop_id, price, history, months_ahead):
        assert history == [9, None, 11]
        return {1: 12, 2: 11, 3: 11, 4: 13}, {}

    monkeypatch.setattr(ai_engine, "predict_prices", forecasts)
    fields = {**BASE, "past_price_1": 9, "past_price_3": 11}
    response = client.post("/api/predict", **{encoding: fields})
    assert response.status_code == 200
    scenarios = response.get_json()["all_strategies"]
    assert scenarios[0]["profit"] == 716
    assert scenarios[0]["total_cost"] == 400
    partial = next(s for s in scenarios if "Partial" in s["strategy"])
    assert "1M" in partial["strategy"]
    assert partial["profit"] == 658
    assert partial["spoilage"] == 3.5


def test_seasonal_fallback_keeps_files_intact(client, tmp_path):
    files = [tmp_path / f"onion_{name}" for name in ("model.pkl", "scaler.pkl", "meta.json")]
    for path in files:
        path.write_bytes(b"unreadable")
    response = client.post("/api/predict", json=BASE)
    assert response.status_code == 200
    assert response.get_json()["model_accuracy"]["note"] == "Seasonal fallback"
    assert all(path.read_bytes() == b"unreadable" for path in files)


def test_monthly_prices_keep_gaps_across_january(monkeypatch):
    class January(datetime.datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 2)

    observed = {}
    def capture(month, year, prices, info):
        observed.update(prices)
        return [0] * 23

    monkeypatch.setattr(ai_engine.datetime, "datetime", January)
    monkeypatch.setattr(ai_engine, "load_model", lambda *args: (True, True, {"full_prices": {}}))
    monkeypatch.setattr(ai_engine, "build_features_yoy", capture)
    ai_engine.predict_prices("onion", 1, 10, [12, None, 14], months_ahead=1)
    assert observed == {"2025,10": 12, "2025,12": 14, "2026,1": 10}
