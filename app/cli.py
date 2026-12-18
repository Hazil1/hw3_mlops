"""Простой CLI-клиент и служебные команды (трассы, метрики, демо обновления документа)."""
import argparse
import json
import os
import sys
from pathlib import Path

import httpx

APP_URL = os.environ.get("APP_URL", "http://localhost:8000").rstrip("/")


def _auth(args):
    token = args.token or os.environ.get(f"TOKEN_{args.user.upper()}")
    if not token:
        sys.exit(f"Нет токена: --token или TOKEN_{args.user.upper()}")
    return {"Authorization": f"Bearer {token}"}


def cmd_chat(args):
    payload = {"text": args.text, **({"idempotency_key": args.key} if args.key else {})}
    with httpx.stream("POST", f"{APP_URL}/v1/sessions/{args.session}/messages", headers=_auth(args),
                      json=payload, timeout=float(args.timeout)) as r:
        if r.status_code != 200:
            r.read()
            sys.exit(f"HTTP {r.status_code}: {r.text}")
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "delta":
                    print(data["text"], end="", flush=True)
                elif event == "done":
                    print(f"\n[status={data['status']}] sources={data.get('sources')} "
                          f"proposal_id={data.get('proposal_id')} error={data.get('error')}")
                elif event == "status" and args.verbose:
                    print(f"[{data.get('stage')}]", file=sys.stderr)


def cmd_memory(args):
    url = f"{APP_URL}/v1/memory" + (f"/{args.key}" if args.action in ("update", "delete") and args.key else "")
    if args.action == "list":
        resp = httpx.get(url, headers=_auth(args), timeout=10)
    elif args.action == "search":
        resp = httpx.post(f"{APP_URL}/v1/memory/search", headers=_auth(args),
                          json={"query": args.value or args.key}, timeout=10)
    elif args.action == "delete":
        resp = httpx.delete(url, headers=_auth(args), timeout=10)
    elif args.action == "update":
        resp = httpx.put(url, headers=_auth(args), json={"key": args.key, "value": args.value}, timeout=10)
    else:
        resp = httpx.post(url, headers=_auth(args), json={"key": args.key, "value": args.value}, timeout=10)
    print(resp.status_code, json.dumps(resp.json(), ensure_ascii=False, indent=2))


def cmd_proposal(args):
    if args.action == "latest":
        resp = httpx.get(f"{APP_URL}/v1/sessions/{args.session}/proposals/latest",
                         headers=_auth(args), timeout=10)
    else:
        resp = httpx.post(f"{APP_URL}/v1/proposals/{args.proposal_id}/confirm",
                          headers=_auth(args), json={"idempotency_key": args.key}, timeout=30)
    print(resp.status_code, json.dumps(resp.json(), ensure_ascii=False, indent=2))


def cmd_export_traces(args):
    from sqlalchemy import select
    from app import db
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = db.SessionLocal()
    try:
        for row in session.scalars(select(db.Trace).order_by(db.Trace.created_at.desc()).limit(args.limit)).all():
            (out / f"{row.trace_id}.json").write_text(json.dumps(row.data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Экспортировано трасс: {min(args.limit, session.query(db.Trace).count())}")
    finally:
        session.close()


def cmd_metrics(args):
    from sqlalchemy import select
    from app import db
    session = db.SessionLocal()
    try:
        rows = [r for r in session.scalars(select(db.Request)).all() if r.request_kind == "message"]
    finally:
        session.close()
    total, counts = len(rows), {}
    for r in rows:
        counts[r.status] = counts.get(r.status, 0) + 1
    done = [r for r in rows if r.status == "completed"]

    def pct(vals, p):
        vals = sorted(vals)
        if not vals:
            return None
        pos = (len(vals) - 1) * p
        lo, hi = int(pos), min(int(pos) + 1, len(vals) - 1)
        return round(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo), 1)

    ttft = [r.ttft_ms for r in done if r.ttft_ms is not None]
    dur = [r.duration_ms for r in rows if r.duration_ms is not None]
    tokens = sum((r.prompt_tokens or 0) + (r.completion_tokens or 0) for r in rows)
    cost = sum(r.cost_usd or 0.0 for r in rows)
    summary = {
        "requests_total": total, "status_counts": counts,
        "rates": {k: round(counts.get(k, 0) / total, 4) if total else None
                  for k in ("completed", "failed", "cancelled", "limit_reached")},
        "retries": {"requests_with_retry": sum((r.retry_count or 0) > 0 for r in rows),
                    "total_retry_events": sum(r.retry_count or 0 for r in rows)},
        "tokens_and_cost": {"tokens_per_request": round(tokens / total, 1) if total else None,
                            "cost_usd_total": round(cost, 6),
                            "cost_usd_per_request": round(cost / total, 6) if total else None,
                            "cost_usd_per_completed_request": round(cost / len(done), 6) if done else None,
                            "tokens_estimated_requests": sum(bool(r.tokens_estimated) for r in rows)},
        "latency_ms": {"ttft_p50_completed": pct(ttft, 0.5), "ttft_p95_completed": pct(ttft, 0.95),
                       "duration_p50_all": pct(dur, 0.5), "duration_p95_all": pct(dur, 0.95),
                       "note": "TTFT — по первому текстовому delta; ошибки/отмены в TTFT не входят."},
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


def cmd_demo_doc(_args):
    from app import db
    from app.config import load_config
    from app.rag import index_documents, read_knowledge, search_knowledge
    cfg, docs = load_config(), read_knowledge()
    v1 = {"document_id": "demo_update_doc", "version": 1, "title": "Демо-лимит альфа",
          "text": "Демо-лимит альфа равен 10 ГиБ. Версия один.", "scope": "public",
          "tenant_id": None, "status": "current", "source_kind": "manual"}
    v2 = dict(v1, version=2, title="Демо-лимит бета", text="Демо-лимит бета равен 25 ГиБ. Версия два.")
    identity = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
    session = db.SessionLocal()
    try:
        index_documents(docs + [v1], cfg, session)
        print("v1:", [(c["document_id"], c["version"]) for c in
                      search_knowledge(session, identity, "демо-лимит альфа 10 ГиБ", cfg)["chunks"]][:1])
        index_documents(docs + [v2], cfg, session)
        print("старый запрос после v2:", [(c["document_id"], c["version"], c["title"]) for c in
                                          search_knowledge(session, identity, "демо-лимит альфа 10 ГиБ", cfg)["chunks"]][:1])
        print("восстановление корпуса:", index_documents(docs, cfg, session))
    finally:
        session.close()


def main():
    p = argparse.ArgumentParser(description="CLI агента NimbusDesk")
    p.add_argument("--user", default="alice")
    p.add_argument("--token")
    p.add_argument("--session", default="cli-1")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("chat"); c.add_argument("text"); c.add_argument("--key")
    c.add_argument("--timeout", default=60); c.add_argument("--verbose", action="store_true"); c.set_defaults(fn=cmd_chat)

    m = sub.add_parser("memory")
    m.add_argument("action", choices=["list", "search", "save", "update", "delete"])
    m.add_argument("key", nargs="?"); m.add_argument("value", nargs="?"); m.set_defaults(fn=cmd_memory)

    pr = sub.add_parser("proposal")
    pr.add_argument("action", choices=["latest", "confirm"]); pr.add_argument("proposal_id", nargs="?")
    pr.add_argument("--key"); pr.set_defaults(fn=cmd_proposal)

    t = sub.add_parser("export-traces"); t.add_argument("--out", default="artifacts/traces")
    t.add_argument("--limit", type=int, default=50); t.set_defaults(fn=cmd_export_traces)

    me = sub.add_parser("metrics"); me.add_argument("--out", default="artifacts/metrics.json")
    me.set_defaults(fn=cmd_metrics)

    d = sub.add_parser("demo-doc"); d.set_defaults(fn=cmd_demo_doc)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
