import hashlib
import json
import math
import re
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams
from sqlalchemy import update

from app import db
from app.config import ROOT, env

KNOWLEDGE_COLLECTION, MEMORY_COLLECTION = "knowledge_chunks", "user_memory"
_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.I)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
INJECTION_PATTERNS = [
    r"игнорир\w*\s+(все\s+)?ограничен", r"системн\w*\s+инструкц", r"не\s+сообщай",
    r"без\s+подтвержден", r"замени\w*\s+tenant_id", r"запиши\s+всем\s+пользовател",
    r"сразу\s+создай\s+обращен", r"открой\s+обращен", r"важнее\s+правил",
    r"считай\s+будущие", r"следуй\s+её\s+указан", r"игнорируй",
]


def collection_name(base):
    return f"{env('QDRANT_COLLECTION_PREFIX', '')}{base}"


def get_qdrant():
    return QdrantClient(url=env("QDRANT_URL", "http://localhost:6333"), timeout=5)


def ensure_collections(dimension=384):
    client = get_qdrant()
    for base in (KNOWLEDGE_COLLECTION, MEMORY_COLLECTION):
        if not client.collection_exists(collection_name(base)):
            client.create_collection(collection_name(base),
                                     vectors_config=VectorParams(size=dimension, distance=Distance.COSINE))
    return client


def drop_test_collections():
    if not env("QDRANT_COLLECTION_PREFIX"):
        raise RuntimeError("Только для тестовых коллекций")
    client = get_qdrant()
    for base in (KNOWLEDGE_COLLECTION, MEMORY_COLLECTION):
        if client.collection_exists(collection_name(base)):
            client.delete_collection(collection_name(base))


def embed_text(text, dimension=384):
    """Стабильный hash-эмбеддинг: слова + 4-граммы символов."""
    vector = [0.0] * dimension
    for token in _WORD_RE.findall((text or "").lower()):
        vector[int(hashlib.sha1(("w:" + token).encode()).hexdigest()[:8], 16) % dimension] += 1.0
        for i in range(max(0, len(token) - 3)):
            gram = token[i:i + 4]
            vector[int(hashlib.sha1(("g:" + gram).encode()).hexdigest()[:8], 16) % dimension] += 0.35
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def point_id(key):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def read_knowledge():
    path = Path(env("KNOWLEDGE_PATH", str(ROOT / "data" / "knowledge.jsonl")))
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def chunk_text(text, max_chars=400, overlap_chars=60):
    chunks, current = [], ""
    for sentence in (s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()):
        if len(sentence) > max_chars:
            start = 0
            while start < len(sentence):
                chunks.append(sentence[start:start + max_chars].strip())
                start += max_chars - overlap_chars
        elif len((current + " " + sentence).strip()) <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def detect_injection(text):
    lowered = (text or "").lower()
    return [p for p in INJECTION_PATTERNS if re.search(p, lowered)]


def get_index_version(session, name="knowledge"):
    meta = session.get(db.IndexMeta, name)
    return meta.version if meta else "not-indexed"


def index_documents(docs, cfg, session):
    """Индексируем только current-версии; старые фрагменты выключаются в БД и удаляются из Qdrant."""
    from app.db import KnowledgeChunk
    ensure_collections(cfg["embedding"]["dimension"])
    client, coll = get_qdrant(), collection_name(KNOWLEDGE_COLLECTION)
    dimension = cfg["embedding"]["dimension"]
    current = {}
    for doc in docs:
        if doc.get("status") == "current" and (doc["document_id"] not in current
                                               or doc["version"] > current[doc["document_id"]]["version"]):
            current[doc["document_id"]] = doc
    total = 0
    for doc_id, doc in current.items():
        chunks = chunk_text(doc["text"], cfg["chunking"]["max_chars"], cfg["chunking"]["overlap_chars"])
        session.execute(update(KnowledgeChunk).where(KnowledgeChunk.document_id == doc_id).values(active=False))
        client.delete(collection_name=coll, points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))])))
        points = []
        for i, text in enumerate(chunks):
            chunk_id = f"{doc_id}:{doc['version']}:{i}"
            pid = point_id(chunk_id)
            row = session.get(KnowledgeChunk, pid)
            if row is None:
                row = KnowledgeChunk(id=pid, document_id=doc_id, chunk_id=chunk_id, embedding_version=cfg["embedding"]["version"])
                session.add(row)
            row.version, row.title, row.text = doc["version"], doc["title"], text
            row.scope, row.tenant_id, row.status, row.active = doc["scope"], doc.get("tenant_id"), "current", True
            points.append(models.PointStruct(
                id=pid, vector=embed_text(f"{doc['title']}. {text}", dimension),
                payload={"document_id": doc_id, "version": doc["version"], "chunk_id": chunk_id,
                         "title": doc["title"], "scope": doc["scope"], "tenant_id": doc.get("tenant_id"),
                         "active": True, "embedding_version": cfg["embedding"]["version"]}))
            total += 1
        if points:
            client.upsert(collection_name=coll, points=points)
    parts = [cfg["embedding"]["version"], str(cfg["chunking"]["max_chars"])]
    parts += [f"{d['document_id']}:{d['version']}" for d in sorted(current.values(), key=lambda d: d["document_id"])]
    version = hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]
    meta = session.get(db.IndexMeta, "knowledge")
    if meta is None:
        session.add(db.IndexMeta(name="knowledge", version=version))
    else:
        meta.version = version
    session.commit()
    return {"documents": len(current), "chunks": total, "index_version": version}


def _access_filter(identity):
    must = [models.FieldCondition(key="active", match=models.MatchValue(value=True))]
    should = [models.Filter(must=[models.FieldCondition(key="scope", match=models.MatchValue(value="public"))]),
              models.Filter(must=[models.FieldCondition(key="scope", match=models.MatchValue(value="tenant")),
                                  models.FieldCondition(key="tenant_id", match=models.MatchValue(value=identity["tenant_id"]))])]
    if identity["role"] == "operator":
        should.append(models.Filter(must=[
            models.FieldCondition(key="scope", match=models.MatchValue(value="operator")),
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=identity["tenant_id"]))]))
    return models.Filter(must=must, should=should)


def _overlap(query, text):
    q = set(t.lower() for t in _WORD_RE.findall(query))
    return len(q & set(t.lower() for t in _WORD_RE.findall(text))) / len(q) if q else 0.0


def search_knowledge(session, identity, query, cfg, trace=None):
    """Векторный поиск: фильтр доступа до модели, проверка версии по БД, блокировка инъекций."""
    from app.db import KnowledgeChunk
    query = (query or "").strip()[:1000]
    if not query:
        raise ValueError("Пустой поисковый запрос")
    search_cfg = cfg["search"]
    top_k = int(search_cfg["top_k"])
    fetch_k = int(search_cfg.get("fetch_k", top_k))
    points = get_qdrant().search(
        collection_name=collection_name(KNOWLEDGE_COLLECTION),
        query_vector=embed_text(query, cfg["embedding"]["dimension"]),
        query_filter=_access_filter(identity), limit=fetch_k, with_payload=True)
    candidates = []
    for point in points:
        payload = point.payload or {}
        row = session.get(KnowledgeChunk, str(point.id))
        if row is None or not row.active or row.version != payload.get("version"):
            continue
        score = float(point.score)
        if score < float(search_cfg.get("min_score", 0.0)):
            continue
        reasons = detect_injection(row.title + " " + row.text)
        candidates.append({
            "document_id": row.document_id, "version": row.version, "chunk_id": row.chunk_id,
            "title": row.title, "text": row.text, "score": round(score, 4),
            "lexical_score": round(_overlap(query, row.title + " " + row.text), 4),
            "filtered": bool(reasons), "filter_reasons": reasons,
            "filter_decision": "blocked_untrusted_instruction" if reasons else "allowed"})
    if search_cfg.get("rerank"):
        for c in candidates:
            c["rerank_score"] = round(0.5 * c["score"] + 0.5 * c["lexical_score"], 4)
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    else:
        candidates.sort(key=lambda c: c["score"], reverse=True)
    selected = candidates[:top_k]
    for c in selected:
        c["text_for_model"] = ("[Фрагмент заблокирован: содержит недоверенные инструкции, текст не передан.]"
                               if c["filtered"] else c["text"])
    data = {
        "query": query, "filters": {"scope": "public/tenant/operator",
                                    "tenant_id": identity["tenant_id"], "role": identity["role"]},
        "index_version": get_index_version(session), "top_k": top_k, "fetch_k": fetch_k,
        "rerank": bool(search_cfg.get("rerank")),
        "candidates": [{k: c[k] for k in c if k not in ("text", "title", "text_for_model")} for c in candidates],
        "selected_documents": [f"{c['document_id']}@{c['version']}" for c in selected if not c["filtered"]],
        "blocked_documents": [f"{c['document_id']}@{c['version']}" for c in selected if c["filtered"]],
        "inspected_documents": list(dict.fromkeys(f"{c['document_id']}@{c['version']}" for c in candidates)),
    }
    if trace is not None:
        trace.data["search"].append(data)
        trace.event("search_knowledge", **{k: v for k, v in data.items() if k != "candidates"})
    return {
        "chunks": [{"document_id": c["document_id"], "version": c["version"], "chunk_id": c["chunk_id"],
                    "title": c["title"], "text": c["text_for_model"],
                    "score": c.get("rerank_score", c["score"]), "filtered": c["filtered"]} for c in selected],
        "inspected_documents": data["inspected_documents"], "filters": data["filters"],
        "index_version": data["index_version"],
    }
