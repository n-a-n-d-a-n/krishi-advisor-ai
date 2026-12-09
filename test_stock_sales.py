import importlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
import database


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "test.db"))
    app = importlib.import_module("app").app
    database.init_db()
    with closing(database.get_db()) as db, db:
        uid = db.execute("INSERT INTO users(name,phone,password_hash) VALUES ('Test','000','test')").lastrowid
        crop = db.execute("SELECT id FROM crops LIMIT 1").fetchone()[0]
        lot = db.execute("INSERT INTO stock(user_id,crop_id,quantity_kg,production_cost) VALUES (?,?,10,2)",
                         (uid, crop)).lastrowid

    def sell(quantity):
        with app.test_client() as client:
            with client.session_transaction() as session:
                session["user_id"] = uid
            response = client.post(f"/stock/sell/{lot}", data={"quantity_kg": quantity, "sale_price": "5"})
            assert response.status_code == 302

    def state():
        with closing(database.get_db()) as db:
            quantity, status = db.execute("SELECT quantity_kg,status FROM stock WHERE id=?", (lot,)).fetchone()
            count, profit = db.execute("SELECT COUNT(*),SUM(profit) FROM sales").fetchone()
            return quantity, status, count, profit
    return sell, state


def test_stock_can_only_be_sold_while_available(inventory):
    sell, state = inventory
    for invalid in ("nan", "inf", "bad", "0", "-1", "11"):
        sell(invalid)
    assert state() == (10, "stored", 0, None)
    sell("3")
    assert state() == (7, "stored", 1, 9)
    sell("7")
    sell("1")
    assert state() == (0, "sold", 2, 30)


def test_competing_sales_cannot_overdraw_a_lot(inventory):
    sell, state = inventory
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(sell, ["7", "7"]))
    assert state() == (3, "stored", 1, 21)


def test_legacy_password_upgrades_only_after_success(inventory):
    import hashlib
    from app import app
    from werkzeug.security import check_password_hash

    legacy = hashlib.sha256(b"test-password").hexdigest()
    with closing(database.get_db()) as db, db:
        db.execute("UPDATE users SET password_hash=?", (legacy,))
    client = app.test_client()
    client.post("/login", data={"phone": "000", "password": "incorrect"})
    with closing(database.get_db()) as db:
        assert db.execute("SELECT password_hash FROM users").fetchone()[0] == legacy
    for _ in range(2):
        response = client.post("/login", data={"phone": "000", "password": "test-password"})
        assert response.status_code == 302 and response.location.endswith("/dashboard")
    with closing(database.get_db()) as db:
        stored = db.execute("SELECT password_hash FROM users").fetchone()[0]
        assert stored != legacy and check_password_hash(stored, "test-password")


def test_restarting_keeps_one_set_of_seed_prices(inventory):
    database.seed_price_history()
    with closing(database.get_db()) as db:
        before = db.execute("SELECT COUNT(*) FROM price_history").fetchone()[0]
    database.seed_price_history()
    with closing(database.get_db()) as db:
        assert db.execute("SELECT COUNT(*) FROM price_history").fetchone()[0] == before > 0
