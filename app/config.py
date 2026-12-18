import hmac
import json
import os
from pathlib import Path

import yaml
from fastapi import Header, HTTPException

ROOT = Path(__file__).resolve().parents[1]


def env(name, default=None):
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def load_config(path=None):
    """Читаем YAML-конфигурацию (baseline/candidate)."""
    path = path or env("AGENT_CONFIG", "configs/baseline.yaml")
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(config_path)
    return cfg


def load_prompt(cfg):
    path = Path(cfg["prompt_file"])
    if not path.is_absolute():
        path = ROOT / path
    return path.read_text(encoding="utf-8")


def load_identities():
    """Тестовые пользователи и их организации из service_state.json."""
    path = Path(env("SERVICE_STATE_PATH", str(ROOT / "data" / "service_state.json")))
    state = json.loads(path.read_text(encoding="utf-8"))
    return {item["user_id"]: item for item in state["identities"]}


def get_identity(authorization: str | None = Header(default=None)):
    """Bearer-токен -> доверенные user_id, tenant_id, роль. Токены лежат в TOKEN_<USER>."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Требуется Bearer-токен")
    token = authorization[len("Bearer "):].strip()
    for user_id, identity in load_identities().items():
        expected = env(f"TOKEN_{user_id.upper()}")
        if expected and hmac.compare_digest(token, expected):
            return identity
    raise HTTPException(status_code=401, detail="Неверный токен")


def check_internal_token(x_internal_token: str | None = Header(default=None)):
    expected = env("INTERNAL_TOKEN", "internal-dev-token")
    if not x_internal_token or not hmac.compare_digest(x_internal_token, expected):
        raise HTTPException(status_code=403, detail="Доступ только для внутренних вызовов")
    return True
