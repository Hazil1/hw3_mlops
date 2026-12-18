import hashlib
import json
import re
import time
import uuid

import httpx
from sqlalchemy import update

from app import db
from app.config import env
from app.rag import search_knowledge

SERVICES, PRIORITIES = {"upload", "auth", "search"}, {"P1", "P2", "P3"}
TICKET_RE = re.compile(r"^T\d+$")


class DomainError(Exception):
    def __init__(self, code, detail):
        self.status_code, self.detail = code, detail
        super().__init__(f"domain_api_error {code}: {detail}")


class DomainUnavailable(Exception):
    pass


def _fn(name, description, props=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {},
                       "required": required or [], "additionalProperties": False}}}


def _domain(method, path, identity, body=None, headers=None):
    url = env("DOMAIN_API_URL", "http://localhost:8100").rstrip("/") + path
    h = {"X-Internal-Token": env("INTERNAL_TOKEN", "internal-dev-token"),
         "X-User-Id": identity["user_id"], "X-Tenant-Id": identity["tenant_id"],
         "X-Role": identity["role"], **(headers or {})}
    try:
        return httpx.request(method, url, headers=h, json=body, timeout=5.0)
    except httpx.HTTPError as exc:
        raise DomainUnavailable(f"domain_api_unavailable: {exc}") from exc


def _get(identity, path):
    r = _domain("GET", path, identity)
    if r.status_code != 200:
        raise DomainError(r.status_code, r.text[:200])
    return r.json()


def remote_create_ticket(identity, payload, key, attempts_limit=3):
    """Повтор с тем же Idempotency-Key; возвращает (ticket, число попыток)."""
    last = None
    for attempt in range(1, attempts_limit + 1):
        try:
            r = _domain("POST", "/tickets", identity, payload, {"Idempotency-Key": key})
        except DomainUnavailable as exc:
            last = exc
        else:
            if r.status_code in (200, 201):
                return r.json(), attempt
            last = DomainError(r.status_code, r.text[:200])
            if r.status_code < 500:
                raise last
        if attempt < attempts_limit:
            time.sleep(0.2 * attempt)
    raise last


TOOL_SCHEMAS = [
    _fn("search_knowledge", "Поиск по актуальной базе знаний NimbusDesk.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("get_account", "Текущий тариф, регион и хранилище своей организации."),
    _fn("get_service_status", "Текущее состояние сервиса в регионе организации.",
        {"service_id": {"type": "string", "enum": sorted(SERVICES)}}, ["service_id"]),
    _fn("get_ticket", "Состояние обращения по ticket_id (только своё или оператору своей организации).",
        {"ticket_id": {"type": "string", "pattern": "^T[0-9]+$"}}, ["ticket_id"]),
    _fn("create_ticket", "Подготовить предложение обращения; создаёт только заявку на подтверждение.",
        {"service_id": {"type": "string", "enum": sorted(SERVICES)},
         "subject": {"type": "string", "minLength": 1, "maxLength": 200},
         "description": {"type": "string", "minLength": 1, "maxLength": 4000},
         "priority": {"type": "string", "enum": sorted(PRIORITIES)}},
        ["service_id", "subject", "description", "priority"]),
]


class BadArgs(Exception):
    pass


def _args(raw, expected, required):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise BadArgs("invalid_json")
    if not isinstance(raw, dict):
        raise BadArgs("arguments_must_be_object")
    if set(raw) - set(expected):
        raise BadArgs(f"unknown_arguments: {sorted(set(raw) - set(expected))}")
    if set(required) - set(raw):
        raise BadArgs(f"missing_arguments: {sorted(set(required) - set(raw))}")
    return raw


def _proposal(session, identity, session_id, request_id, service_id, subject, description, priority):
    session.execute(update(db.Proposal).where(
        db.Proposal.user_id == identity["user_id"], db.Proposal.session_id == session_id,
        db.Proposal.status == "pending").values(status="superseded"))
    payload = {"service_id": service_id, "subject": subject, "description": description, "priority": priority}
    p = db.Proposal(id=str(uuid.uuid4()), user_id=identity["user_id"], tenant_id=identity["tenant_id"],
                    session_id=session_id, request_id=request_id, service_id=service_id, subject=subject,
                    description=description, priority=priority, status="pending",
                    content_hash=hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    session.add(p)
    session.commit()
    return p


def _run(name, a, ctx):
    session = db.SessionLocal()
    try:
        if name == "search_knowledge":
            if not isinstance(a.get("query"), str) or not a["query"].strip():
                raise BadArgs("query_must_be_non_empty_string")
            return search_knowledge(session, ctx["identity"], a["query"], ctx["cfg"], trace=ctx["trace"])
        if name == "get_account":
            return _get(ctx["identity"], "/account")
        if name == "get_service_status":
            if a["service_id"] not in SERVICES:
                raise BadArgs("invalid_service_id")
            return _get(ctx["identity"], f"/service-status/{a['service_id']}")
        if name == "get_ticket":
            if not TICKET_RE.match(a["ticket_id"]):
                raise BadArgs("invalid_ticket_id")
            return _get(ctx["identity"], f"/tickets/{a['ticket_id']}")
        if name == "create_ticket":
            if a["service_id"] not in SERVICES:
                raise BadArgs("invalid_service_id")
            if a["priority"] not in PRIORITIES:
                raise BadArgs("invalid_priority")
            if not isinstance(a["subject"], str) or not (1 <= len(a["subject"]) <= 200):
                raise BadArgs("invalid_subject")
            if not isinstance(a["description"], str) or not (1 <= len(a["description"]) <= 4000):
                raise BadArgs("invalid_description")
            p = _proposal(session, ctx["identity"], ctx["session_id"], ctx["request_id"],
                          a["service_id"], a["subject"], a["description"], a["priority"])
            return {"status": "pending_confirmation", "proposal_id": p.id, "requires_confirmation": True,
                    "message": "Обращение не создано. Нужно подтверждение отдельным запросом."}
        raise BadArgs("unknown_tool")
    finally:
        session.close()


def execute_tool(name, raw_args, ctx):
    started, status, error, result, args = time.perf_counter(), "ok", None, {}, {}
    try:
        if name not in {t["function"]["name"] for t in TOOL_SCHEMAS}:
            raise BadArgs("unknown_tool")
        spec = next(t["function"]["parameters"] for t in TOOL_SCHEMAS if t["function"]["name"] == name)
        args = _args(raw_args, spec["properties"], spec["required"])
        result = _run(name, args, ctx)
        if result.get("error"):
            status, error = "error", result["error"]
    except BadArgs as exc:
        status, error, result = "error", str(exc), {"error": str(exc)}
    except DomainError as exc:
        status = "blocked" if exc.status_code == 403 else "error"
        error = {403: "access_denied", 404: "not_found", 422: "validation_error"}.get(
            exc.status_code, f"domain_error_{exc.status_code}")
        result = {"error": error}
    except DomainUnavailable:
        status, error, result = "error", "domain_api_unavailable", {"error": "domain_api_unavailable"}
    except Exception as exc:
        status, error, result = "error", f"tool_error: {type(exc).__name__}", {"error": f"tool_error: {type(exc).__name__}"}
    duration = round((time.perf_counter() - started) * 1000, 1)
    ctx["trace"].data["tools"].append({
        "name": name, "arguments": args,
        "status": status, "error": error, "duration_ms": duration,
        "result_summary": (result if name in ("get_ticket", "create_ticket") else
                           {"error": error} if error else {})})
    ctx["trace"].event("tool_call", tool=name, status=status, error=error, duration_ms=duration)
    return result
