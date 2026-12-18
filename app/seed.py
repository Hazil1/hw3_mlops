import json

from app import db
from app.config import load_config
from app.rag import ensure_collections, index_documents, read_knowledge
from domain.main import load_state, seed_domain


def seed():
    cfg = load_config()
    db.init_db()
    ensure_collections(cfg["embedding"]["dimension"])
    session = db.SessionLocal()
    try:
        domain_counts = seed_domain(session)
        docs = read_knowledge()
        index_stats = index_documents(docs, cfg, session)
    finally:
        session.close()
    return {
        "domain": domain_counts,
        "knowledge": index_stats,
        "config_version": cfg["version"],
        "embedding_version": cfg["embedding"]["version"],
        "service_state_tickets": len(load_state()["tickets"]),
    }


if __name__ == "__main__":
    print(json.dumps(seed(), ensure_ascii=False, indent=2))
