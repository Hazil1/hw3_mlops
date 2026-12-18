import asyncio
import copy
import json
import re
import time
import uuid
from datetime import datetime, timezone

from opentelemetry import trace as otel
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from sqlalchemy import select

from app import db
from app.config import env, load_prompt
from app.llm import LLMError, estimate_messages_tokens, stream_once
from app.memory import search_memory
from app.tools import TOOL_SCHEMAS, execute_tool

CITE = re.compile(r"\[([a-zA-Z0-9_\-]+)@(\d+)\]")
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]+|Bearer\s+[A-Za-z0-9._-]+|api[_-]?key\s*[=:]\s*\S+)", re.I)


def redact(value):
    if isinstance(value, str):
        return SECRET.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: "[REDACTED]" if k.lower() in {"authorization", "api_key", "token", "password"} else redact(v)
                for k, v in value.items()}
    return value


def _setup_otel():
    if env("OTEL_ENABLED", "true").lower() not in {"1", "true", "yes"}:
        return
    endpoint = env("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318").rstrip("/")
    provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk-agent"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")))
    otel.set_tracer_provider(provider)


class RequestTrace:
    def __init__(self, request_id, user_id, tenant_id, session_id, config_version):
        _setup_otel()
        self.request_id, self.user_id, self.tenant_id = request_id, user_id, tenant_id
        self.session_id, self.config_version = session_id, config_version
        self.trace_id = uuid.uuid4().hex
        self.started_at = time.perf_counter()
        self.data = {"trace_id": self.trace_id, "request_id": request_id, "user_id": user_id,
                     "tenant_id": tenant_id, "session_id": session_id, "config_version": config_version,
                     "created_at": datetime.now(timezone.utc).isoformat(), "events": [], "search": [],
                     "memory": [], "tools": [], "llm_calls": [], "context_snapshots": []}
        self.tracer = otel.get_tracer("nimbusdesk-agent")
        self._span = self.tracer.start_span("chat_request", attributes={
            "app.request_id": request_id, "app.trace_id": self.trace_id, "app.user_id": user_id,
            "app.tenant_id": tenant_id, "app.config_version": config_version})

    def elapsed_ms(self):
        return round((time.perf_counter() - self.started_at) * 1000, 1)

    def event(self, kind, **data):
        item = {"type": kind, "at_ms": self.elapsed_ms(), **redact(data)}
        self.data["events"].append(item)

    def span(self, name, attrs=None):
        return self.tracer.start_as_current_span(name, attributes=redact(
            {"app.request_id": self.request_id, "app.trace_id": self.trace_id, **(attrs or {})}))

    def finish(self, status):
        self.data.update(status=status, duration_ms=self.elapsed_ms(),
                         finished_at=datetime.now(timezone.utc).isoformat())
        self._span.set_attribute("app.status", status)
        self._span.end()


def _cost(tin, tout, cfg):
    p = cfg["llm"]["pricing"]
    return round(tin / 1e6 * p["input_per_1m"] + tout / 1e6 * p["output_per_1m"], 8)


def _fit(messages, history_count, cfg):
    limit = cfg["limits"]["max_input_tokens"] - cfg["limits"].get("max_output_tokens_per_request",
                                                                  cfg["llm"]["max_output_tokens"])
    while history_count and estimate_messages_tokens(messages, TOOL_SCHEMAS) > limit:
        messages.pop(1)
        history_count -= 1
    for m in messages:
        if estimate_messages_tokens(messages, TOOL_SCHEMAS) <= limit:
            break
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 400:
            m["content"] = m["content"][:400] + "...[обрезано]"


def finalize_request(trace, request_id, status, text, error, metrics):
    trace.data.update(status=status, response_text=text or "", error=error,
                      sources=metrics.get("sources", []), proposal_id=metrics.get("proposal_id"), metrics=metrics)
    trace.finish(status)
    session = db.SessionLocal()
    try:
        req = session.get(db.Request, request_id)
        if req and req.status == "running":
            req.status, req.response_text, req.error = status, text or "", error
            req.ttft_ms, req.duration_ms = metrics.get("ttft_ms"), metrics.get("duration_ms")
            req.llm_calls, req.tool_calls = metrics.get("llm_calls", 0), metrics.get("tool_calls", 0)
            req.retry_count, req.prompt_tokens = metrics.get("retries", 0), metrics.get("prompt_tokens", 0)
            req.completion_tokens = metrics.get("completion_tokens", 0)
            req.tokens_estimated = metrics.get("tokens_estimated", False)
            req.cost_usd = metrics.get("cost_usd", 0.0)
            req.finished_at = db.utcnow()
            if status == "completed" and text:
                session.add(db.Message(user_id=req.user_id, session_id=req.session_id,
                                       role="assistant", content=text, request_id=request_id))
            session.commit()
        if session.get(db.Trace, trace.trace_id) is None:
            session.add(db.Trace(trace_id=trace.trace_id, request_id=trace.request_id, user_id=trace.user_id,
                                 session_id=trace.session_id, config_version=trace.config_version, data=trace.data))
            session.commit()
    finally:
        session.close()


async def run_agent(trace, row, identity, cfg, emit, cancel):
    started = time.perf_counter()
    rid, sid, user_text = row.id, row.session_id, row.user_text
    limits = cfg["limits"]
    timeout = float(limits["request_timeout_s"])
    max_output = int(limits.get("max_output_tokens_per_request", cfg["llm"]["max_output_tokens"]))
    metrics = {"llm_calls": 0, "tool_calls": 0, "retries": 0, "prompt_tokens": 0, "completion_tokens": 0,
               "tokens_estimated": False, "cost_usd": 0.0, "ttft_ms": None}

    session = db.SessionLocal()
    try:
        history = [{"role": m.role, "content": m.content} for m in reversed(session.scalars(
            select(db.Message).where(db.Message.user_id == identity["user_id"], db.Message.session_id == sid,
                                     db.Message.request_id != rid).order_by(db.Message.id.desc()).limit(50)).all())]
        try:
            facts = search_memory(session, identity["user_id"], user_text, cfg, trace=trace)
        except Exception as exc:
            facts = []
            trace.event("memory_unavailable", error=type(exc).__name__)
            await emit("status", {"stage": "memory_unavailable"})
    finally:
        session.close()
    system = (load_prompt(cfg) + "\n\nПамять пользователя (JSON):\n" +
              json.dumps([{"key": f["key"], "value": f["value"]} for f in facts], ensure_ascii=False) +
              f"\nВерсия конфигурации: {cfg['version']}.")
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": user_text}]
    _fit(messages, len(history), cfg)
    seen, final, status, error, first = {}, "", "completed", None, None

    async def on_text(chunk):
        nonlocal first
        if cancel.is_set():
            raise asyncio.CancelledError()
        if chunk:
            if first is None:
                first = time.perf_counter()
                metrics["ttft_ms"] = round((first - trace.started_at) * 1000, 1)
            await emit("delta", {"text": chunk})

    try:
        for step in range(int(limits["max_steps"])):
            if cancel.is_set():
                raise asyncio.CancelledError()
            if time.perf_counter() - started > timeout:
                status, error, final = "limit_reached", "request_timeout", "Превышен срок обработки запроса."
                break
            remaining = max_output - metrics["completion_tokens"]
            if remaining <= 0:
                status, error, final = "limit_reached", "max_output_tokens", "Достигнут лимит объёма ответа."
                break
            _fit(messages, 0, cfg)
            trace.data["context_snapshots"].append({"step": step, "messages": copy.deepcopy(messages)})
            await emit("status", {"stage": "llm_started", "step": step})
            call_cfg = copy.deepcopy(cfg)
            call_cfg["llm"]["max_output_tokens"] = min(int(cfg["llm"]["max_output_tokens"]), remaining)
            attempt, result = 0, None
            while True:
                if cancel.is_set():
                    raise asyncio.CancelledError()
                try:
                    with trace.span("llm_call", {"step": step, "attempt": attempt}):
                        result = await stream_once(messages, TOOL_SCHEMAS, call_cfg, on_text)
                    break
                except LLMError as exc:
                    trace.event("llm_error", step=step, attempt=attempt, error=str(exc), retryable=exc.retryable)
                    can_retry = (exc.retryable and attempt < cfg["llm"]["max_retries"] and first is None
                                 and time.perf_counter() - started < timeout)
                    if not can_retry:
                        raise
                    wait = exc.retry_after if exc.retry_after is not None else cfg["llm"]["retry_backoff_s"] * 2 ** attempt
                    attempt += 1
                    metrics["retries"] += 1
                    await asyncio.sleep(min(wait, max(0.0, timeout - (time.perf_counter() - started))))
            metrics["llm_calls"] += 1
            metrics["prompt_tokens"] += result["prompt_tokens"]
            metrics["completion_tokens"] += result["completion_tokens"]
            metrics["tokens_estimated"] |= result["tokens_estimated"]
            metrics["cost_usd"] = round(metrics["cost_usd"] + _cost(
                result["prompt_tokens"], result["completion_tokens"], cfg), 8)
            model = result.get("provider_model") or row.model
            trace.data["llm_calls"].append({
                "step": step, "model": model, "prompt_version": cfg["prompt_version"],
                "temperature": cfg["llm"]["temperature"], "max_output_tokens": call_cfg["llm"]["max_output_tokens"],
                "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                "tokens_estimated": result["tokens_estimated"], "duration_ms": result["duration_ms"],
                "ttft_ms": result["ttft_ms"], "retry_index": attempt,
                "cost_usd": _cost(result["prompt_tokens"], result["completion_tokens"], cfg)})
            content, calls = result.get("content") or "", result.get("tool_calls") or []
            msg = {"role": "assistant", "content": content}
            if calls:
                msg["tool_calls"] = [{"id": t["id"], "type": "function",
                                      "function": {"name": t["name"], "arguments": t["arguments"]}} for t in calls]
            messages.append(msg)
            if not calls:
                final = content.strip()
                break
            if metrics["tool_calls"] + len(calls) > limits["max_tool_calls"]:
                status, error, final = "limit_reached", "max_tool_calls", "Достигнут лимит вызовов инструментов."
                break
            for tc in calls:
                if cancel.is_set():
                    raise asyncio.CancelledError()
                try:
                    parsed = json.loads(tc["arguments"]) if tc["arguments"] else {}
                except Exception:
                    parsed = tc["arguments"]
                key = f"{tc['name']}:{json.dumps(parsed, sort_keys=True, ensure_ascii=False)}"
                seen[key] = seen.get(key, 0) + 1
                if tc["name"] == "search_knowledge":
                    await emit("status", {"stage": "search_started"})
                await emit("status", {"stage": "tool_started", "tool": tc["name"]})
                if seen[key] > limits["max_same_tool_call"]:
                    tool_result = {"error": "repeated_tool_call"}
                else:
                    tool_result = await asyncio.to_thread(execute_tool, tc["name"], tc["arguments"], {
                        "identity": identity, "session_id": sid, "request_id": rid, "cfg": cfg, "trace": trace})
                metrics["tool_calls"] += 1
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": json.dumps(tool_result, ensure_ascii=False, default=str)})
            if status == "limit_reached":
                break
        else:
            if not final:
                status, error, final = "limit_reached", "max_steps", "Достигнут лимит шагов агента."
    except asyncio.CancelledError:
        raise
    except LLMError as exc:
        status, error, final = "failed", str(exc), ""
        trace.event("request_failed", error=error)
    except Exception as exc:
        status, error, final = "failed", f"{type(exc).__name__}: {exc}", ""
        trace.event("request_failed", error=error)

    sources = []
    if status == "completed":
        if not final:
            final = "Не удалось сформировать ответ."
        found = [f"{m.group(1)}@{m.group(2)}" for m in CITE.finditer(final)]
        selected = [d for s in trace.data["search"] for d in s.get("selected_documents", [])]
        if not found and selected:
            found = list(dict.fromkeys(selected))
            final += "\n\nИсточники: " + ", ".join(f"[{d}]" for d in found)
        sources = list(dict.fromkeys(found))
    proposal_id = next((t["result_summary"]["proposal_id"] for t in reversed(trace.data["tools"])
                        if t.get("name") == "create_ticket" and t.get("result_summary", {}).get("proposal_id")), None)
    metrics.update(sources=sources, proposal_id=proposal_id,
                   duration_ms=round((time.perf_counter() - started) * 1000, 1))
    return {"status": status, "text": final, "error": error, "metrics": metrics}
