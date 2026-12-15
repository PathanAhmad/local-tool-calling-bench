"""Every request is written down, because a model's behaviour is a measurement and measurements that
are not stored cannot be compared next month.
"""
import os
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DB_URL = os.environ.get("BENCH_DB_URL", "sqlite:///runs.db")

# An in-memory SQLite database belongs to its connection, so the default pool would give each session a
# fresh, empty one and every query would report that the table does not exist. Hold a single connection
# for that case only; a file-backed database keeps the normal pool.
if ":memory:" in DB_URL:
    from sqlalchemy.pool import StaticPool
    engine = create_engine(DB_URL, future=True, poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
else:
    engine = create_engine(DB_URL, future=True)


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    model: Mapped[str] = mapped_column(String(120), index=True)
    question: Mapped[str] = mapped_column(Text)
    # tool_call | answer | call_written_as_text. Indexed because the only question worth asking of this
    # table is how often each outcome happened, per model.
    outcome: Mapped[str] = mapped_column(String(32), index=True)
    tool_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_arguments: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    prefill_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    generate_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    generated_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generate_tokens_per_s: Mapped[float | None] = mapped_column(Float, nullable=True)


def init_db():
    Base.metadata.create_all(engine)


def save(**kw) -> int:
    with Session(engine) as s:
        run = Run(**kw)
        s.add(run)
        s.commit()
        return run.id


def recent(limit=50, model=None):
    with Session(engine) as s:
        q = select(Run).order_by(Run.id.desc()).limit(limit)
        if model:
            q = q.where(Run.model == model)
        return list(s.scalars(q))


def stats():
    """Counts per model and outcome, done in SQL rather than by pulling every row into Python."""
    with Session(engine) as s:
        rows = s.execute(
            select(Run.model, Run.outcome, func.count(Run.id))
            .group_by(Run.model, Run.outcome)).all()
        speeds = s.execute(
            select(Run.model, Run.generate_tokens_per_s)
            .where(Run.generate_tokens_per_s.is_not(None))).all()
    return rows, speeds
