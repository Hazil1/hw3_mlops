import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psycopg
import pytest

ROOT = Path(__file__).resolve().parents[1]
TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://nimbus:nimbus@localhost:5432/nimbus_test")
DOMAIN_PORT, APP_PORT = 18100, 18200

os.environ.update({
    "DATABASE_URL": TEST_DB,
    "QDRANT_COLLECTION_PREFIX": os.environ.get("QDRANT_COLLECTION_PREFIX", "test_"),
    "QDRANT_URL": os.environ.get("QDRANT_URL", "http://localhost:6333"),
    "LLM_PROVIDER": "fake", "AGENT_CONFIG": "configs/baseline.yaml",
    "INTERNAL_TOKEN": "internal-dev-token", "OTEL_ENABLED": "false",
    "TOKEN_ALICE": "dev-token-alice", "TOKEN_ANTON": "dev-token-anton",
    "TOKEN_OLGA": "dev-token-olga", "TOKEN_BORIS": "dev-token-boris",
    "DOMAIN_API_URL": f"http://127.0.0.1:{DOMAIN_PORT}",
    "APP_URL": f"http://127.0.0.1:{APP_PORT}",
})


def _ensure_db():
    dsn = TEST_DB.replace("postgresql+psycopg://", "postgresql://")
    admin = dsn.rsplit("/", 1)[0] + "/postgres"
    with psycopg.connect(admin, autocommit=True) as conn:
        name = dsn.rsplit("/", 1)[1]
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone():
            conn.execute(f'CREATE DATABASE "{name}"')


def _wait(url, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Сервис не поднялся: {url}")


def _start(module, port, log_name):
    log = open(f"/tmp/{log_name}", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", module, "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT), env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
    proc._log = log
    return proc


@pytest.fixture(scope="session", autouse=True)
def services():
    _ensure_db()
    from app import db
    from app.config import load_config
    from app.rag import ensure_collections
    db.init_db()
    ensure_collections(load_config()["embedding"]["dimension"])
    procs = [_start("domain.main:app", DOMAIN_PORT, "nimbus_test_domain.log"),
             _start("app.main:app", APP_PORT, "nimbus_test_app.log")]
    try:
        _wait(f"http://127.0.0.1:{DOMAIN_PORT}/health")
        _wait(f"http://127.0.0.1:{APP_PORT}/health")
        yield
    finally:
        for proc in reversed(procs):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            proc._log.close()


@pytest.fixture(autouse=True)
def reset_state(services):
    from sqlalchemy import text
    from app import db
    from app.rag import drop_test_collections
    from app.seed import seed
    from domain.main import DomainBase
    try:
        drop_test_collections()
    except Exception:
        pass
    tables = [t.name for t in db.Base.metadata.tables.values()] + \
             [t.name for t in DomainBase.metadata.tables.values()]
    with db.engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE " + ", ".join(f'"{t}"' for t in tables) + " RESTART IDENTITY CASCADE"))
    seed()
    yield
