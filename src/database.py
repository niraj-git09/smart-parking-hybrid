"""SQLAlchemy ORM models and SQLite persistence layer (Layer 2).

Implements Section III-C of the paper:
- Bay(id, code, section, distance_to_exit, ev_flag, accessible_flag, status)
- Event(id, bay_id, bay_code, previous_status, new_status, source, timestamp)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from src.allocation import BaySpec, build_default_60_bays

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "smart_parking.db"

Base = declarative_base()


class Bay(Base):
    __tablename__ = "bays"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(16), unique=True, nullable=False)
    section = Column(String(4), nullable=False, index=True)
    distance_to_exit = Column(Float, nullable=False)
    ev_flag = Column(Boolean, default=False, nullable=False)
    accessible_flag = Column(Boolean, default=False, nullable=False)
    status = Column(String(16), default="vacant", nullable=False)


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    bay_id = Column(Integer, ForeignKey("bays.id"), nullable=False, index=True)
    bay_code = Column(String(16), nullable=False)
    previous_status = Column(String(16), nullable=False)
    new_status = Column(String(16), nullable=False)
    source = Column(String(32), default="manual", nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


def make_engine(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )


engine = make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(db_engine=engine) -> None:
    """Create tables and seed the 60-bay topology if empty."""
    Base.metadata.create_all(bind=db_engine)
    local_session = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)
    with local_session() as db:
        if db.query(Bay).count() == 0:
            for spec in build_default_60_bays():
                db.add(
                    Bay(
                        id=spec.id,
                        code=spec.code,
                        section=spec.section,
                        distance_to_exit=spec.distance_to_exit,
                        ev_flag=spec.ev_flag,
                        accessible_flag=spec.accessible_flag,
                        status=spec.status,
                    )
                )
            db.commit()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def bay_rows_to_specs(rows: list[Bay]) -> list[BaySpec]:
    return [
        BaySpec(
            id=r.id,
            code=r.code,
            section=r.section,
            distance_to_exit=r.distance_to_exit,
            ev_flag=r.ev_flag,
            accessible_flag=r.accessible_flag,
            status=r.status,
        )
        for r in rows
    ]
