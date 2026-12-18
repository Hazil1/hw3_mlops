import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, create_engine, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

ROOT = Path(__file__).resolve().parents[1]
TOKEN = os.environ.get("INTERNAL_TOKEN", "internal-dev-token")
SERVICES, PRIORITIES = {"upload", "auth", "search"}, {"P1", "P2", "P3"}
TICKET_RE = re.compile(r"^T\d+$")
FAULTS = {}


class DomainBase(DeclarativeBase):
    pass


class Account(DomainBase):
    __tablename__ = "domain_accounts"
    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    plan: Mapped[str] = mapped_column(String(32), nullable=False)
    region: Mapped[str] = mapped_column(String(16), nullable=False)
    storage_used_gib: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_limit_gib: Mapped[int] = mapped_column(Integer, nullable=False)


class Status(DomainBase):
    __tablename__ = "domain_service_statuses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    service_id: Mapped[str] = mapped_column(String(32), nullable=False)
    region: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    incident_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    __table_args__ = (UniqueConstraint("service_id", "region"),)


class Ticket(DomainBase):
    __tablename__ = "domain_tickets"
    ticket_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    service_id: Mapped[str] = mapped_column(String(32), nullable=False)
    subject: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[str] = mapped_column(String(8), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class Idempotency(DomainBase):
    __tablename__ = "domain_idempotency"
    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(256), primary_key=True)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    ticket_id: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


engine = create_engine(os.environ.get("DATABASE_URL", "postgresql+psycopg://nimbus:nimbus@localhost:5432/nimbus"),
                       pool_pre_ping=True, future=True)
DomainSessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


def load_state():
    path = Path(os.environ.get("SERVICE_STATE_PATH", str(ROOT / "data" / "service_state.json")))
    return json.loads(path.read_text(encoding="utf-8"))


def seed_domain(session):
    """Идемпотентная загрузка начальных данных; новые обращения не затрагиваются."""
    state = load_state()
    for item in state["accounts"]:
        session.execute(insert(Account).values(**item).on_conflict_do_nothing(index_elements=["tenant_id"]))
    for item in state["service_statuses"]:
        session.execute(insert(Status).values(**item).on_conflict_do_nothing(index_elements=["service_id", "region"]))
    for item in state["tickets"]:
        session.execute(insert(Ticket).values(**item).on_conflict_do_nothing(index_elements=["ticket_id"]))
    session.commit()
    return {"accounts": len(state["accounts"]), "statuses": len(state["service_statuses"]),
            "tickets": len(state["tickets"])}


app = FastAPI(title="NimbusDesk Domain API")


class TicketIn(BaseModel):
    service_id: str = Field(min_length=1, max_length=32)
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: str = Field(min_length=2, max_length=2)


class FaultIn(BaseModel):
    count: int = 1


def db_session():
    session = DomainSessionLocal()
    try:
        yield session
    finally:
        session.close()


def internal(x_internal_token: str | None = Header(default=None)):
    if not x_internal_token or not hmac.compare_digest(x_internal_token, TOKEN):
        raise HTTPException(403, "internal_token_required")


def caller(user_id: str | None = Header(default=None, alias="X-User-Id"),
           tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
           role: str | None = Header(default=None, alias="X-Role"), _=Depends(internal)):
    if not user_id or not tenant_id or role not in {"user", "operator"}:
        raise HTTPException(403, "identity_mismatch")
    return {"user_id": user_id, "tenant_id": tenant_id, "role": role}


def as_dict(obj, keys):
    return {k: getattr(obj, k) for k in keys}


@app.get("/health")
def health(session=Depends(db_session)):
    session.execute(text("SELECT 1"))
    return {"service": "domain-api", "status": "ok"}


@app.get("/account")
def account(me=Depends(caller), session=Depends(db_session)):
    row = session.get(Account, me["tenant_id"])
    if not row:
        raise HTTPException(404, "account_not_found")
    return as_dict(row, ["tenant_id", "name", "plan", "region", "storage_used_gib", "storage_limit_gib"])


@app.get("/service-status/{service_id}")
def service_status(service_id: str, me=Depends(caller), session=Depends(db_session)):
    if service_id not in SERVICES:
        raise HTTPException(400, "invalid_service_id")
    region = session.get(Account, me["tenant_id"]).region
    row = session.scalar(select(Status).where(Status.service_id == service_id, Status.region == region))
    return as_dict(row, ["service_id", "region", "status", "incident_id", "description"])


@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: str, me=Depends(caller), session=Depends(db_session)):
    if not TICKET_RE.match(ticket_id):
        raise HTTPException(400, "invalid_ticket_id")
    row = session.get(Ticket, ticket_id)
    if not row:
        raise HTTPException(404, "ticket_not_found")
    if row.tenant_id != me["tenant_id"] or (me["role"] == "user" and row.user_id != me["user_id"]):
        raise HTTPException(403, "access_denied")
    return as_dict(row, ["ticket_id", "user_id", "tenant_id", "service_id",
                         "subject", "description", "priority", "status"])


@app.post("/tickets", status_code=201)
def create_ticket(body: TicketIn, me=Depends(caller), session=Depends(db_session),
                  key: str | None = Header(default=None, alias="Idempotency-Key")):
    if body.service_id not in SERVICES or body.priority not in PRIORITIES:
        raise HTTPException(422, "invalid_ticket")
    if not key or len(key) > 200:
        raise HTTPException(422, "idempotency_key_required")
    payload = body.model_dump()
    phash = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"{me['user_id']}:{key}"})
    existing = session.get(Idempotency, (me["user_id"], key))
    if existing:
        if existing.payload_hash != phash:
            session.rollback()
            raise HTTPException(409, "idempotency_key_conflict")
        row = session.get(Ticket, existing.ticket_id)
        return as_dict(row, ["ticket_id", "user_id", "tenant_id", "service_id", "subject",
                             "description", "priority", "status"])
    session.execute(text("SELECT pg_advisory_xact_lock(987654321)"))
    nums = [int(t[1:]) for t in session.scalars(select(Ticket.ticket_id)).all() if TICKET_RE.match(t)]
    row = Ticket(ticket_id=f"T{max(nums + [100]) + 1}", user_id=me["user_id"], tenant_id=me["tenant_id"],
                 service_id=body.service_id, subject=body.subject, description=body.description,
                 priority=body.priority, status="open")
    session.add(row)
    session.add(Idempotency(user_id=me["user_id"], idempotency_key=key, payload_hash=phash, ticket_id=row.ticket_id))
    lose = FAULTS.get("lost_write_response_once", 0) > 0
    if lose:
        FAULTS["lost_write_response_once"] -= 1
    session.commit()
    if lose:
        raise HTTPException(500, "simulated_lost_response_after_commit")
    return as_dict(row, ["ticket_id", "user_id", "tenant_id", "service_id", "subject",
                         "description", "priority", "status"])


@app.post("/_admin/faults/{name}")
def set_fault(name: str, body: FaultIn, _=Depends(internal)):
    FAULTS[name] = body.count
    return {"fault": name, "counter": body.count}


@app.delete("/_admin/faults")
def clear_faults(_=Depends(internal)):
    FAULTS.clear()
    return {"status": "cleared"}
