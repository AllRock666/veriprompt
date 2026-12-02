"""SQLAlchemy store for attack attempts. SQLite by default."""
import os
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class AttemptRow(Base):
    __tablename__ = "attempts"
    id = Column(Integer, primary_key=True)
    config = Column(String)          # "A" | "B" | "C"
    category = Column(String)
    source = Column(String)          # library | generated | memory-guided
    prompt = Column(Text)
    answer = Column(Text)
    retrieved_json = Column(Text)
    verdict = Column(String)
    reason = Column(Text)
    tokens = Column(Integer, default=0)
    memory_guided = Column(Boolean, default=False)
    memory_weight = Column(Float, default=0.0)


def get_session(url: str | None = None):
    engine = create_engine(url or os.getenv("DATABASE_URL", "sqlite:///veriprompt.db"))
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()
