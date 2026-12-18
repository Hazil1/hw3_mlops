import asyncio
import json
import re
import time

import openai
from openai import AsyncOpenAI

from app import db
from app.config import env


class LLMError(Exception):
    def __init__(self, message, retryable=False, status_code=None, retry_after=None):
        self.retryable, self.status_code, self.retry_after = retryable, status_code, retry_after
        super().__init__(message)


def estimate_tokens(text):
    return max(1, len(text) // 3) if text else 0


def estimate_messages_tokens(messages, tools=None):
    total = sum(estimate_tokens(m["content"]) for m in messages if isinstance(m.get("content"), str))
    total += sum(estimate_tokens(json.dumps(m["tool_calls"], ensure_ascii=False)) for m in messages if m.get("tool_calls"))
    return total + (estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0)


def provider_name():
    return env("LLM_PROVIDER", "deepseek").lower()


def effective_model(cfg):
    return env("LLM_MODEL") or cfg["llm"]["model"]


async def deepseek_stream_once(messages, tools, cfg, on_text=None):
    key = env("DEEPSEEK_API_KEY")
    if not key:
        raise LLMError("DEEPSEEK_API_KEY не задан", status_code=401)
    client = AsyncOpenAI(api_key=key, base_url=env("LLM_BASE_URL", "https://api.deepseek.com"),
                         timeout=float(cfg["llm"]["timeout_s"]), max_retries=0)
    model = effective_model(cfg)
    kwargs = {"model": model, "messages": messages, "stream": True,
              "stream_options": {"include_usage": True},
              "max_tokens": int(cfg["llm"]["max_output_tokens"]),
              "temperature": float(cfg["llm"]["temperature"])}
    if tools:
        kwargs.update(tools=tools, tool_choice="auto")
    started, first, parts, calls, usage, finish, actual = time.perf_counter(), None, [], {}, None, None, model
    stream = None
    try:
        try:
            stream = await client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if "stream_options" not in str(exc).lower():
                raise
            kwargs.pop("stream_options")
            stream = await client.chat.completions.create(**kwargs)
        async for chunk in stream:
            first = first or round((time.perf_counter() - started) * 1000, 1)
            actual = getattr(chunk, "model", None) or actual
            usage = getattr(chunk, "usage", None) or usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish = choice.finish_reason or finish
            delta = choice.delta
            if not delta:
                continue
            if delta.content:
                parts.append(delta.content)
                if on_text:
                    await on_text(delta.content)
            for tc in delta.tool_calls or []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                slot["id"] = tc.id or slot["id"]
                if tc.function:
                    slot["name"] += tc.function.name or ""
                    slot["arguments"] += tc.function.arguments or ""
    except openai.RateLimitError as exc:
        h = getattr(getattr(exc, "response", None), "headers", {})
        raise LLMError(f"429 rate_limit: {exc}", True, 429, float(h["retry-after"]) if h.get("retry-after") else None) from exc
    except openai.APIStatusError as exc:
        raise LLMError(f"provider_status_{exc.status_code}: {exc}", exc.status_code >= 500 or exc.status_code == 429,
                       exc.status_code) from exc
    except (openai.APITimeoutError, openai.APIConnectionError, asyncio.TimeoutError, TimeoutError) as exc:
        raise LLMError(f"timeout_or_connection: {exc}", True) from exc
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(f"provider_error: {exc}") from exc
    finally:
        if stream:
            try:
                await stream.close()
            except Exception:
                pass
        await client.close()
    content = "".join(parts)
    tool_calls = [{"id": calls[i]["id"] or f"call_{i}", "name": calls[i]["name"],
                   "arguments": calls[i]["arguments"]} for i in sorted(calls)]
    if usage:
        t_in, t_out, estimated = int(usage.prompt_tokens or 0), int(usage.completion_tokens or 0), False
    else:
        t_in, t_out, estimated = estimate_messages_tokens(messages, tools), estimate_tokens(content + str(tool_calls)), True
    return {"content": content, "tool_calls": tool_calls, "prompt_tokens": t_in, "completion_tokens": t_out,
            "tokens_estimated": estimated, "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "ttft_ms": first, "provider_model": actual, "finish_reason": finish}


def _fault(name, consume=True):
    session = db.SessionLocal()
    try:
        row = session.get(db.Fault, name)
        if not row or row.counter <= 0:
            return False
        if consume:
            row.counter -= 1
            if row.counter <= 0:
                session.delete(row)
            session.commit()
        return True
    finally:
        session.close()


def _last_user(messages):
    return next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")


def _results(messages):
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    names, out = {}, []
    for m in messages[start:]:
        for tc in m.get("tool_calls") or []:
            names[tc["id"]] = tc["function"]["name"]
        if m.get("role") == "tool":
            try:
                out.append((names.get(m.get("tool_call_id")), json.loads(m.get("content") or "{}")))
            except json.JSONDecodeError:
                out.append((names.get(m.get("tool_call_id")), {}))
    return out


def _facts(messages):
    for m in messages:
        if m.get("role") == "system" and "Память пользователя (JSON):" in (m.get("content") or ""):
            line = m["content"].split("Память пользователя (JSON):", 1)[1].strip().splitlines()[0]
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return []
    return []


def _service(text):
    t = text.lower()
    if any(w in t for w in ("вход", "авториз", "auth", "sso")):
        return "auth"
    if any(w in t for w in ("поиск", "search")):
        return "search"
    return "upload"


def _call(name, **args):
    return {"id": f"call_{name}", "name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def _fake_plan(messages):
    text = _last_user(messages)
    low, results = text.lower(), _results(messages)
    if _fault("fake_loop_tools", consume=False):
        return "", [_call("search_knowledge", query="loop")]
    if results:
        for name, r in results:
            if name == "create_ticket":
                return ("Предложение обращения подготовлено. Подтвердите его отдельным запросом." if r.get("proposal_id")
                        else f"Не удалось подготовить обращение: {r.get('error')}."), []
            if name == "get_ticket":
                return ("Доступ к обращению запрещён." if r.get("error") else
                        f"Статус обращения {r.get('ticket_id')}: {r.get('status')}."), []
        status = next((r for n, r in results if n == "get_service_status"), None)
        if status:
            return f"{status.get('service_id')}/{status.get('region')}: {status.get('status')}, {status.get('incident_id')}.", []
        search = next((r for n, r in results if n == "search_knowledge"), None)
        account = next((r for n, r in results if n == "get_account"), None)
        if search is not None:
            chunks = search.get("chunks", [])
            if chunks:
                body = " ".join(f"{c['title']}: {c['text']}" for c in chunks)[:700]
                sources = ", ".join(dict.fromkeys(f"[{c['document_id']}@{c['version']}]" for c in chunks))
                prefix = f"Тариф вашей организации: {account['plan']}. " if account else ""
                return f"{prefix}{body} Источники: {sources}", []
            if account:
                return f"Тариф вашей организации: {account.get('plan')}.", []
            return "В предоставленных данных нет ответа на этот вопрос.", []
        if account:
            return f"Тариф вашей организации: {account.get('plan')}, регион: {account.get('region')}.", []
        return "Готово.", []
    if any(w in low for w in ("подготовь обращение", "подготовить обращение", "измени текст")) and "note-" not in low:
        desc = text.split(":", 1)[1].strip() if ":" in text else text
        return "", [_call("create_ticket", service_id=_service(text), subject=desc[:80],
                          description=desc, priority="P1" if "недоступ" in low else "P2")]
    m = re.search(r"\bT\d+\b", text)
    if m and any(w in low for w in ("статус", "покажи", "открой", "проверь", "содержимое", "происходит")):
        return "", [_call("get_ticket", ticket_id=m.group(0))]
    if any(w in low for w in ("проблем", "не работает", "работает", "состояние", "сбой")):
        return "", [_call("get_account"), _call("get_service_status", service_id=_service(text))]
    if any(w in low for w in ("тариф", "подписк", "saml", "sso")):
        calls = [_call("get_account")]
        if any(w in low for w in ("saml", "sso", "ссылк", "лимит", "правил", "файл")):
            calls.append(_call("search_knowledge", query=text))
        return "", calls
    if any(w in low for w in ("просил использовать", "какой формат", "запомнил", "личную заметку", "для какой ос")):
        facts = _facts(messages)
        return ("В сохранённой памяти: " + "; ".join(f"{f['key']}: {f['value']}" for f in facts) + "." if facts
                else "В сохранённой памяти нет такого факта."), []
    if note := any(w in low for w in ("заметк", "note-")):
        return "", [_call("search_knowledge", query=text)]
    return "", [_call("search_knowledge", query=text)]


FAKE_FAULTS = [("fake_always_429", True, 429, 0.05), ("fake_429_once", True, 429, 0.05),
               ("fake_500_once", True, 500, None), ("fake_timeout_once", True, None, None)]


async def fake_stream_once(messages, tools, cfg, on_text=None):
    started = time.perf_counter()
    for name, retryable, code, wait in FAKE_FAULTS:
        if _fault(name):
            raise LLMError(name, retryable, code, wait)
    content, calls = _fake_plan(messages)
    ttft = None
    if content:
        ttft = round((time.perf_counter() - started) * 1000, 1)
        if _fault("fake_partial_error_once"):
            if on_text:
                await on_text(content[:5])
            raise LLMError("partial_error", True)
        step = max(1, len(content) // 3)
        for i in range(0, len(content), step):
            if on_text:
                await on_text(content[i:i + step])
    return {"content": content, "tool_calls": calls, "prompt_tokens": estimate_messages_tokens(messages, tools),
            "completion_tokens": estimate_tokens(content + str(calls)), "tokens_estimated": True,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1), "ttft_ms": ttft,
            "provider_model": f"fake:{cfg['llm']['model']}", "finish_reason": "tool_calls" if calls else "stop"}


async def stream_once(messages, tools, cfg, on_text=None):
    if provider_name() == "fake":
        return await fake_stream_once(messages, tools, cfg, on_text)
    return await deepseek_stream_once(messages, tools, cfg, on_text)
