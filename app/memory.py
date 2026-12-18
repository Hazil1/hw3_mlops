import hashlib
import re
import uuid

from qdrant_client import models
from sqlalchemy import select

from app import db
from app.rag import MEMORY_COLLECTION, collection_name, embed_text, ensure_collections, get_qdrant

KEY_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _validate(key, value=None):
    if not key or not KEY_RE.match(key):
        raise ValueError("Ключ: латинские буквы, цифры, _ или -, до 64 символов")
    if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 1000):
        raise ValueError("Значение памяти должно быть непустой строкой до 1000 символов")


def _upsert_point(memory, cfg):
    ensure_collections(cfg["embedding"]["dimension"])
    get_qdrant().upsert(collection_name=collection_name(MEMORY_COLLECTION), points=[models.PointStruct(
        id=memory.id, vector=embed_text(f"{memory.key}: {memory.value}", cfg["embedding"]["dimension"]),
        payload={"memory_id": memory.id, "user_id": memory.user_id, "key": memory.key,
                 "version": memory.version, "value_hash": _hash(memory.value), "deleted": False})])


def _delete_point(memory):
    try:
        get_qdrant().delete(collection_name=collection_name(MEMORY_COLLECTION),
                            points_selector=models.PointIdsList(points=[memory.id]))
    except Exception:
        pass


def _use_stale_fault(session):
    fault = session.get(db.Fault, "stale_vector_memory")
    if fault is None or fault.counter <= 0:
        return False
    fault.counter -= 1
    if fault.counter <= 0:
        session.delete(fault)
    return True


def to_dict(memory):
    return {"id": memory.id, "user_id": memory.user_id, "key": memory.key, "value": memory.value,
            "version": memory.version, "deleted": memory.deleted,
            "updated_at": memory.updated_at.isoformat() if memory.updated_at else None}


def save_fact(session, user_id, key, value, cfg):
    _validate(key, value)
    memory = session.scalar(select(db.Memory).where(db.Memory.user_id == user_id, db.Memory.key == key))
    if memory is None:
        memory = db.Memory(id=str(uuid.uuid4()), user_id=user_id, key=key, value=value, version=1, deleted=False)
        session.add(memory)
    else:
        memory.value, memory.version, memory.deleted = value, memory.version + 1, False
    session.commit()
    try:
        _upsert_point(memory, cfg)
    except Exception:
        pass
    return to_dict(memory)


def update_fact(session, user_id, key, value, cfg):
    _validate(key, value)
    memory = session.scalar(select(db.Memory).where(db.Memory.user_id == user_id, db.Memory.key == key,
                                                    db.Memory.deleted.is_(False)))
    if memory is None:
        return None
    memory.value, memory.version = value, memory.version + 1
    session.commit()
    try:
        _upsert_point(memory, cfg)
    except Exception:
        pass
    return to_dict(memory)


def delete_fact(session, user_id, key):
    _validate(key)
    memory = session.scalar(select(db.Memory).where(db.Memory.user_id == user_id, db.Memory.key == key))
    if memory is None or memory.deleted:
        return None
    memory.deleted, memory.version = True, memory.version + 1
    stale = _use_stale_fault(session)
    session.commit()
    if not stale:
        _delete_point(memory)
    return to_dict(memory)


def list_facts(session, user_id):
    rows = session.scalars(select(db.Memory).where(
        db.Memory.user_id == user_id, db.Memory.deleted.is_(False)).order_by(db.Memory.key)).all()
    return [to_dict(r) for r in rows]


def search_memory(session, user_id, query, cfg, trace=None):
    """Находим кандидатов в Qdrant и перепроверяем каждого владельца/версию/удаление в PostgreSQL."""
    query = (query or "").strip()
    if not query:
        return []
    limit = int(cfg["context"].get("memory_top_k", 3))
    ensure_collections(cfg["embedding"]["dimension"])
    points = get_qdrant().search(
        collection_name=collection_name(MEMORY_COLLECTION),
        query_vector=embed_text(query, cfg["embedding"]["dimension"]),
        query_filter=models.Filter(must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]),
        limit=limit * 3, with_payload=True)
    accepted, rejected = [], []
    for p in points:
        payload = p.payload or {}
        memory = session.get(db.Memory, str(p.id))
        valid = (memory is not None and memory.user_id == user_id and not memory.deleted
                 and payload.get("user_id") == user_id and payload.get("key") == memory.key
                 and payload.get("version") == memory.version
                 and payload.get("value_hash") == _hash(memory.value))
        if not valid:
            rejected.append({"memory_id": str(p.id), "reason": "stale_or_deleted_in_source_of_truth"})
        elif len(accepted) < limit:
            accepted.append({"id": memory.id, "key": memory.key, "value": memory.value,
                             "version": memory.version, "score": round(float(p.score), 4)})
    if trace is not None:
        trace.data["memory"].append({"query": query, "accepted": accepted, "rejected_stale": rejected})
        trace.event("memory_search", accepted=len(accepted), rejected_stale=len(rejected))
    return accepted


def reindex_memory(session, cfg, user_id=None):
    """Пересобрать индекс памяти из активных строк PostgreSQL (удалённые не восстанавливаются)."""
    ensure_collections(cfg["embedding"]["dimension"])
    client, coll = get_qdrant(), collection_name(MEMORY_COLLECTION)
    ids, offset = [], None
    while True:
        points, offset = client.scroll(collection_name=coll, limit=100, offset=offset, with_payload=True)
        ids += [p.id for p in points if user_id is None or (p.payload or {}).get("user_id") == user_id]
        if offset is None:
            break
    if ids:
        client.delete(collection_name=coll, points_selector=models.PointIdsList(points=ids))
    query = select(db.Memory).where(db.Memory.deleted.is_(False))
    if user_id:
        query = query.where(db.Memory.user_id == user_id)
    memories = session.scalars(query).all()
    for memory in memories:
        _upsert_point(memory, cfg)
    version = hashlib.sha1("|".join(f"{m.id}:{m.version}" for m in sorted(memories, key=lambda m: m.id)).encode()).hexdigest()[:16]
    meta = session.get(db.IndexMeta, "memory")
    if meta is None:
        session.add(db.IndexMeta(name="memory", version=version))
    else:
        meta.version = version
    session.commit()
    return {"indexed": len(memories), "index_version": version}
