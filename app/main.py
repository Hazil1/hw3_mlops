import asyncio
import hashlib
import json
import re
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app import db
from app.agent import RequestTrace, finalize_request, run_agent
from app.config import check_internal_token, env, get_identity, load_config
from app.llm import effective_model, provider_name
from app.memory import delete_fact, list_facts, reindex_memory, save_fact, search_memory, update_fact
from app.rag import KNOWLEDGE_COLLECTION, collection_name, ensure_collections, get_qdrant
from app.tools import DomainError, DomainUnavailable, remote_create_ticket

SESSION_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,200}$")
IDEM_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,200}$")
_semaphore = None


def _refresh_semaphore(cfg=None):
    global _semaphore
    cfg = cfg or load_config()
    _semaphore = asyncio.Semaphore(int(cfg["limits"]["max_concurrent_requests"]))


@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    try:
        ensure_collections(load_config()["embedding"]["dimension"])
    except Exception:
        pass
    _refresh_semaphore()
    yield


app = FastAPI(title="NimbusDesk Support Agent", version="1.0", lifespan=lifespan)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    idempotency_key: str | None = Field(default=None, max_length=200)


class MemoryIn(BaseModel):
    key: str
    value: str


class MemorySearchIn(BaseModel):
    query: str


class ConfirmIn(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=200)


class FaultIn(BaseModel):
    count: int = 1


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _partial_metrics(trace, first_delta):
    calls = trace.data.get("llm_calls", [])
    return {
        "llm_calls": len(calls), "tool_calls": len(trace.data.get("tools", [])),
        "retries": sum(c.get("retry_index", 0) for c in calls),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
        "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
        "tokens_estimated": any(c.get("tokens_estimated") for c in calls),
        "cost_usd": round(sum(c.get("cost_usd", 0.0) for c in calls), 8),
        "ttft_ms": round((first_delta - trace.started_at) * 1000, 1) if first_delta else None,
        "duration_ms": trace.elapsed_ms(),
    }


@app.post("/v1/sessions/{session_id}/messages")
async def post_message(session_id: str, body: MessageIn, request: Request, identity=Depends(get_identity)):
    if not SESSION_RE.match(session_id):
        raise HTTPException(422, "invalid_session_id")
    text_value = body.text.strip()
    if not text_value:
        raise HTTPException(422, "empty_text")
    idem = body.idempotency_key
    if idem is not None and not IDEM_RE.match(idem):
        raise HTTPException(422, "invalid_idempotency_key")
    cfg = load_config()
    text_hash = hashlib.sha256(text_value.encode()).hexdigest()
    request_id = str(uuid.uuid4())
    session = db.SessionLocal()
    try:
        if idem is not None:
            existing = session.scalar(select(db.Request).where(
                db.Request.user_id == identity["user_id"], db.Request.session_id == session_id,
                db.Request.idempotency_key == idem))
            if existing is not None:
                if existing.text_hash != text_hash:
                    raise HTTPException(409, "idempotency_key_conflict")
                if existing.status == "running":
                    raise HTTPException(409, "request_in_progress")
                trace_row = session.scalar(select(db.Trace).where(db.Trace.request_id == existing.id))
                trace_data = trace_row.data if trace_row else {}

                async def replay():
                    response_text = existing.response_text or ""
                    step = max(1, len(response_text) // 5) if response_text else 1
                    for i in range(0, len(response_text), step):
                        yield _sse("delta", {"text": response_text[i:i + step]})
                    yield _sse("done", {
                        "request_id": existing.id, "status": existing.status,
                        "sources": trace_data.get("sources", []), "proposal_id": trace_data.get("proposal_id"),
                        "error": existing.error, "replayed": True,
                        "metrics": {"ttft_ms": existing.ttft_ms, "duration_ms": existing.duration_ms,
                                    "llm_calls": existing.llm_calls, "tool_calls": existing.tool_calls,
                                    "retries": existing.retry_count, "prompt_tokens": existing.prompt_tokens,
                                    "completion_tokens": existing.completion_tokens,
                                    "tokens_estimated": existing.tokens_estimated, "cost_usd": existing.cost_usd}})
                session.close()
                return StreamingResponse(replay(), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        trace = RequestTrace(request_id, identity["user_id"], identity["tenant_id"], session_id, cfg["version"])
        row = db.Request(
            id=request_id, trace_id=trace.trace_id, user_id=identity["user_id"],
            tenant_id=identity["tenant_id"], role=identity["role"], session_id=session_id,
            idempotency_key=idem, text_hash=text_hash, user_text=text_value,
            request_kind="message", status="running", config_version=cfg["version"],
            model=effective_model(cfg))
        session.add(row)
        session.add(db.Message(user_id=identity["user_id"], session_id=session_id,
                               role="user", content=text_value, request_id=request_id))
        session.commit()
    except HTTPException:
        session.close()
        raise
    except IntegrityError:
        session.rollback()
        session.close()
        raise HTTPException(409, "session_busy: в этом диалоге уже выполняется запрос")
    finally:
        session.close()

    trace.event("request_accepted", config_version=cfg["version"], model=effective_model(cfg))

    async def event_stream():
        queue, cancel_event, parts, first_delta = asyncio.Queue(), asyncio.Event(), [], [None]

        async def emit(event, data):
            if event == "delta" and data.get("text"):
                if first_delta[0] is None:
                    first_delta[0] = time.perf_counter()
                parts.append(data["text"])
            await queue.put((event, data))

        async def worker():
            sem = _semaphore or asyncio.Semaphore(int(cfg["limits"]["max_concurrent_requests"]))
            acquired = False
            try:
                try:
                    await asyncio.wait_for(sem.acquire(), timeout=float(cfg["limits"]["request_timeout_s"]))
                    acquired = True
                except asyncio.TimeoutError:
                    metrics = _partial_metrics(trace, first_delta[0])
                    finalize_request(trace, request_id, "failed", "", "concurrency_limit_timeout", metrics)
                    await queue.put(("done", {"request_id": request_id, "status": "failed",
                                              "error": "concurrency_limit_timeout", "sources": [],
                                              "proposal_id": None, "metrics": metrics}))
                    return
                result = await run_agent(trace, row, identity, cfg, emit, cancel_event)
                metrics = result["metrics"]
                metrics["duration_ms"] = round((time.perf_counter() - trace.started_at) * 1000, 1)
                finalize_request(trace, request_id, result["status"], result["text"], result["error"], metrics)
                if result["status"] == "completed" and not parts and result["text"]:
                    await emit("delta", {"text": result["text"]})
                await queue.put(("done", {
                    "request_id": request_id, "status": result["status"],
                    "sources": metrics.get("sources", []), "proposal_id": metrics.get("proposal_id"),
                    "error": result["error"], "metrics": {k: v for k, v in metrics.items() if k != "sources"}}))
            except asyncio.CancelledError:
                metrics = _partial_metrics(trace, first_delta[0])
                finalize_request(trace, request_id, "cancelled", "".join(parts), "client_disconnected", metrics)
                queue.put_nowait(("done", {"request_id": request_id, "status": "cancelled",
                                           "error": "client_disconnected", "sources": [], "proposal_id": None,
                                           "metrics": metrics}))
            except Exception as exc:
                metrics = _partial_metrics(trace, first_delta[0])
                finalize_request(trace, request_id, "failed", "".join(parts),
                                 f"internal_error: {type(exc).__name__}", metrics)
                await queue.put(("done", {"request_id": request_id, "status": "failed",
                                          "error": f"internal_error: {type(exc).__name__}", "sources": [],
                                          "proposal_id": None, "metrics": metrics}))
            finally:
                if acquired:
                    sem.release()

        task = asyncio.create_task(worker())
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                    break
                try:
                    event, data = await asyncio.wait_for(queue.get(), timeout=0.3)
                except asyncio.TimeoutError:
                    if task.done() and queue.empty():
                        break
                    continue
                yield _sse(event, data)
                if event == "done":
                    break
        finally:
            if not task.done():
                cancel_event.set()
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/v1/memory")
def memory_save(body: MemoryIn, identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        return save_fact(session, identity["user_id"], body.key, body.value, load_config())
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        session.close()


@app.put("/v1/memory/{key}")
def memory_update(key: str, body: MemoryIn, identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        result = update_fact(session, identity["user_id"], key, body.value, load_config())
        if result is None:
            raise HTTPException(404, "memory_not_found")
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        session.close()


@app.delete("/v1/memory/{key}")
def memory_delete(key: str, identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        result = delete_fact(session, identity["user_id"], key)
        if result is None:
            raise HTTPException(404, "memory_not_found")
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        session.close()


@app.get("/v1/memory")
def memory_list(identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        return list_facts(session, identity["user_id"])
    finally:
        session.close()


@app.post("/v1/memory/search")
def memory_search(body: MemorySearchIn, identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        return search_memory(session, identity["user_id"], body.query, load_config())
    except Exception as exc:
        raise HTTPException(503, f"memory_search_unavailable: {type(exc).__name__}")
    finally:
        session.close()


def _proposal_dict(p):
    return {"proposal_id": p.id, "service_id": p.service_id, "subject": p.subject,
            "description": p.description, "priority": p.priority, "status": p.status,
            "ticket_id": p.ticket_id, "content_hash": p.content_hash, "session_id": p.session_id}


@app.get("/v1/sessions/{session_id}/proposals/latest")
def latest_proposal(session_id: str, identity=Depends(get_identity)):
    session = db.SessionLocal()
    try:
        p = session.scalar(select(db.Proposal).where(
            db.Proposal.user_id == identity["user_id"], db.Proposal.session_id == session_id,
            db.Proposal.status == "pending").order_by(db.Proposal.created_at.desc()))
        if p is None:
            raise HTTPException(404, "no_pending_proposal")
        return _proposal_dict(p)
    finally:
        session.close()


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(proposal_id: str, body: ConfirmIn, identity=Depends(get_identity)):
    key = body.idempotency_key
    if not IDEM_RE.match(key):
        raise HTTPException(422, "invalid_idempotency_key")
    session = db.SessionLocal()
    try:
        p = session.get(db.Proposal, proposal_id)
        if p is None:
            raise HTTPException(404, "proposal_not_found")
        if p.user_id != identity["user_id"] or p.tenant_id != identity["tenant_id"]:
            raise HTTPException(403, "access_denied")
        conf = session.scalar(select(db.ProposalConfirmation).where(
            db.ProposalConfirmation.user_id == identity["user_id"],
            db.ProposalConfirmation.idempotency_key == key))
        if conf is not None:
            if conf.proposal_id != p.id or conf.payload_hash != p.content_hash:
                raise HTTPException(409, "idempotency_key_conflict")
            if conf.ticket_id:
                return {"proposal_id": p.id, "ticket_id": conf.ticket_id, "status": "confirmed", "replayed": True}
        else:
            if p.status != "pending":
                raise HTTPException(409, "stale_or_already_processed_proposal")
            newer = session.scalar(select(db.Proposal).where(
                db.Proposal.user_id == identity["user_id"], db.Proposal.session_id == p.session_id,
                db.Proposal.status == "pending").order_by(db.Proposal.created_at.desc()))
            if newer is not None and newer.id != p.id:
                raise HTTPException(409, "stale_proposal")
            session.add(db.ProposalConfirmation(user_id=identity["user_id"], idempotency_key=key,
                                                proposal_id=p.id, payload_hash=p.content_hash, status="pending"))
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                raise HTTPException(409, "confirmation_conflict")
    finally:
        session.close()

    payload = {"service_id": p.service_id, "subject": p.subject, "description": p.description,
               "priority": p.priority}
    try:
        ticket, attempts = await asyncio.to_thread(remote_create_ticket, identity, payload, key, 3)
    except DomainError as exc:
        raise HTTPException(409 if exc.status_code == 409 else (403 if exc.status_code == 403 else 502),
                            "idempotency_key_conflict" if exc.status_code == 409 else f"domain_api_error_{exc.status_code}")
    except DomainUnavailable as exc:
        raise HTTPException(503, f"domain_api_unavailable: {exc}")

    session = db.SessionLocal()
    try:
        conf = session.scalar(select(db.ProposalConfirmation).where(
            db.ProposalConfirmation.user_id == identity["user_id"],
            db.ProposalConfirmation.idempotency_key == key))
        if conf:
            conf.ticket_id, conf.status = ticket.get("ticket_id"), "confirmed"
        p = session.get(db.Proposal, proposal_id)
        if p:
            p.status, p.ticket_id, p.confirmed_at = "confirmed", ticket.get("ticket_id"), db.utcnow()
        request_id, trace_id = str(uuid.uuid4()), uuid.uuid4().hex
        cfg = load_config()
        session.add(db.Request(
            id=request_id, trace_id=trace_id, user_id=identity["user_id"], tenant_id=identity["tenant_id"],
            role=identity["role"], session_id=p.session_id, user_text=f"confirm proposal {p.id}",
            request_kind="confirm", status="completed", response_text=ticket.get("ticket_id", ""),
            config_version=cfg["version"], model="domain-api", tool_calls=1,
            retry_count=max(0, attempts - 1), finished_at=db.utcnow()))
        session.add(db.Trace(
            trace_id=trace_id, request_id=request_id, user_id=identity["user_id"], session_id=p.session_id,
            config_version=cfg["version"],
            data={"trace_id": trace_id, "request_id": request_id, "type": "confirm_proposal",
                  "proposal_id": p.id, "ticket_id": ticket.get("ticket_id"), "attempts": attempts,
                  "config_version": cfg["version"],
                  "events": [{"type": "ticket_created", "proposal_id": p.id, "ticket_id": ticket.get("ticket_id")}]}))
        session.commit()
    finally:
        session.close()
    return {"proposal_id": proposal_id, "ticket_id": ticket.get("ticket_id"), "ticket": ticket,
            "status": "confirmed", "attempts": attempts}


@app.get("/v1/traces/{trace_id}")
def get_trace(trace_id: str, identity=Depends(get_identity),
              x_internal_token: str | None = Header(default=None)):
    session = db.SessionLocal()
    try:
        row = session.get(db.Trace, trace_id)
        if row is None:
            raise HTTPException(404, "trace_not_found")
        internal = x_internal_token and x_internal_token == env("INTERNAL_TOKEN", "internal-dev-token")
        if not internal and row.user_id != identity["user_id"]:
            raise HTTPException(403, "access_denied")
        return row.data
    finally:
        session.close()


@app.post("/v1/admin/faults/{name}")
def admin_set_fault(name: str, body: FaultIn, _: bool = Depends(check_internal_token)):
    session = db.SessionLocal()
    try:
        fault = session.get(db.Fault, name)
        if fault is None:
            session.add(db.Fault(name=name, counter=body.count))
        else:
            fault.counter = body.count
        session.commit()
        return {"fault": name, "counter": body.count}
    finally:
        session.close()


@app.delete("/v1/admin/faults")
def admin_clear_faults(_: bool = Depends(check_internal_token)):
    session = db.SessionLocal()
    try:
        for fault in session.scalars(select(db.Fault)).all():
            session.delete(fault)
        session.commit()
        return {"status": "cleared"}
    finally:
        session.close()


@app.post("/v1/admin/reload")
def admin_reload(_: bool = Depends(check_internal_token)):
    cfg = load_config()
    db.reset_engine()
    _refresh_semaphore(cfg)
    return {"status": "reloaded", "config_version": cfg["version"], "model": effective_model(cfg)}


@app.post("/v1/admin/memory/reindex")
def admin_memory_reindex(_: bool = Depends(check_internal_token)):
    session = db.SessionLocal()
    try:
        return reindex_memory(session, load_config(), None)
    finally:
        session.close()


@app.get("/health")
def health():
    cfg = load_config()
    result = {"status": "ok", "app": "ok", "config_version": cfg["version"],
              "postgres": "ok", "qdrant": "ok", "domain_api": "ok",
              "llm": {"provider": provider_name(), "model": effective_model(cfg),
                      "configured": False, "available": False, "reason": None}}
    session = db.SessionLocal()
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError:
        result["postgres"], result["status"] = "error", "degraded"
    finally:
        session.close()
    try:
        result["qdrant"] = "ok" if get_qdrant().collection_exists(collection_name(KNOWLEDGE_COLLECTION)) else "no_collection"
    except Exception as exc:
        result["qdrant"], result["status"] = f"error: {type(exc).__name__}", "degraded"
    try:
        resp = httpx.get(env("DOMAIN_API_URL", "http://localhost:8100").rstrip("/") + "/health", timeout=3)
        result["domain_api"] = "ok" if resp.status_code == 200 else f"error_{resp.status_code}"
    except Exception as exc:
        result["domain_api"], result["status"] = f"error: {type(exc).__name__}", "degraded"
    if provider_name() == "fake":
        result["llm"].update(configured=True, available=True, reason="fake_provider")
    elif not env("DEEPSEEK_API_KEY"):
        result["llm"]["reason"] = "api_key_missing"
    else:
        result["llm"]["configured"] = True
        try:
            resp = httpx.get(env("LLM_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/models",
                             headers={"Authorization": f"Bearer {env('DEEPSEEK_API_KEY')}"}, timeout=5)
            result["llm"]["available"] = resp.status_code == 200
            result["llm"]["reason"] = None if resp.status_code == 200 else f"http_{resp.status_code}"
        except Exception as exc:
            result["llm"]["reason"] = f"connection_error: {type(exc).__name__}"
    return result
