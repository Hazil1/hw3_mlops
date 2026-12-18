import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.config import ROOT, env, load_config
from app.llm import effective_model, provider_name

APP_URL = os.environ.get("APP_URL", "http://127.0.0.1:8000").rstrip("/")
MIX = [
    {"kind": "rag", "text": "Пройдёт ли файл 1025 МиБ на Team?"},
    {"kind": "rag", "text": "Сколько дней хранится корзина на Team?"},
    {"kind": "tool", "text": "Какой у моей организации сейчас тариф?"},
    {"kind": "tool", "text": "Проверь статус моего обращения T100."},
    {"kind": "tools", "text": "Есть ли сейчас проблема с загрузкой у нас?"},
]


def pct(values, p):
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * p
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 1)


async def one_request(client, token, session, text, kind, warmup=False):
    start = time.perf_counter()
    rec = {"session": session, "kind": kind, "warmup": warmup, "prompt": text,
           "ttft_ms": None, "duration_ms": None, "success": False, "status": None,
           "error": None, "http_status": None, "metrics": {}}
    try:
        async with client.stream("POST", f"{APP_URL}/v1/sessions/{session}/messages",
                                 headers={"Authorization": f"Bearer {token}"},
                                 json={"text": text}, timeout=120) as r:
            rec["http_status"] = r.status_code
            if r.status_code != 200:
                rec["error"] = f"http_{r.status_code}"
                return rec
            event = None
            async for line in r.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "delta" and data.get("text") and rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round((time.perf_counter() - start) * 1000, 1)
                    elif event == "done":
                        rec.update(status=data.get("status"), error=data.get("error"),
                                   success=data.get("status") == "completed",
                                   metrics=data.get("metrics", {}), request_id=data.get("request_id"))
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["duration_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return rec


async def run_level(token, concurrency, requests_count, warmup, run_id):
    timeout, limits = httpx.Timeout(120, connect=10), httpx.Limits(max_connections=max(20, concurrency * 2))
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        records = [await one_request(client, token, f"load-{run_id}-c{concurrency}-warmup-{i}",
                                     MIX[i % len(MIX)]["text"], MIX[i % len(MIX)]["kind"], True)
                   for i in range(warmup)]
        sem = asyncio.Semaphore(concurrency)

        async def bounded(i):
            async with sem:
                mix = MIX[i % len(MIX)]
                return await one_request(client, token, f"load-{run_id}-c{concurrency}-r{i}",
                                         mix["text"], mix["kind"])
        started = time.perf_counter()
        results = await asyncio.gather(*(bounded(i) for i in range(requests_count)))
        wall = time.perf_counter() - started
    ok = [r for r in results if r["success"]]
    ttft = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    dur = [r["duration_ms"] for r in results if r["duration_ms"] is not None]
    statuses, errors = {}, {}
    for r in results:
        statuses[r["status"] or f"http_{r['http_status']}"] = statuses.get(r["status"] or f"http_{r['http_status']}", 0) + 1
        if not r["success"]:
            key = str(r["error"])[:120]
            errors[key] = errors.get(key, 0) + 1
    summary = {
        "concurrency": concurrency, "requests": requests_count, "warmup_requests": warmup,
        "successes": len(ok), "errors": len(results) - len(ok),
        "success_rate": round(len(ok) / requests_count, 4),
        "status_counts": statuses, "error_counts": errors,
        "ttft_ms_p50": pct(ttft, 0.5), "ttft_ms_p95": pct(ttft, 0.95),
        "duration_ms_p50": pct(dur, 0.5), "duration_ms_p95": pct(dur, 0.95),
        "throughput_requests_per_s": round(requests_count / wall, 4), "wall_seconds": round(wall, 3),
        "prompt_tokens": sum(r["metrics"].get("prompt_tokens", 0) for r in results),
        "completion_tokens": sum(r["metrics"].get("completion_tokens", 0) for r in results),
        "cost_usd": round(sum(r["metrics"].get("cost_usd", 0.0) for r in results), 6),
        "llm_calls": sum(r["metrics"].get("llm_calls", 0) for r in results),
        "retries": sum(r["metrics"].get("retries", 0) for r in results),
        "ttft_samples": len(ttft),
        "p95_uncertainty_note": "Выборка 30: p95 — эмпирический квантиль с широкой неопределённостью.",
    }
    return summary, records + results


async def main_async(args):
    cfg = load_config(f"configs/{args.config}.yaml")
    health = httpx.get(f"{APP_URL}/health", timeout=5).json()
    if health.get("config_version") != cfg["version"]:
        raise SystemExit(f"Активна {health.get('config_version')}; выполните make switch CONFIG={args.config}")
    token = env("TOKEN_ALICE")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in str(args.concurrency).split(",") if x.strip()]
    summaries = []
    for c in levels:
        print(f"concurrency={c}, запросов={args.requests}, прогрев={args.warmup}...")
        summary, records = await run_level(token, c, args.requests, args.warmup, run_id)
        raw_path = out / f"{args.config}_c{c}_{run_id}.jsonl"
        raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        summary["raw_path"] = str(raw_path)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    full = {"run_id": run_id, "config": cfg["name"], "config_version": cfg["version"],
            "model": effective_model(cfg), "provider": provider_name(), "mix": MIX,
            "max_output_tokens": cfg["llm"]["max_output_tokens"],
            "max_concurrent_requests": cfg["limits"]["max_concurrent_requests"],
            "pricing": cfg["llm"]["pricing"], "levels": summaries}
    path = out / f"{args.config}_load_{run_id}_summary.json"
    path.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline")
    p.add_argument("--concurrency", default="4")
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", default=str(ROOT / "artifacts" / "load"))
    asyncio.run(main_async(p.parse_args()))
