"""SQLAlchemy ORM models — Phase 2."""
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Facet(Base):
    __tablename__ = "facets"

    facet_id = Column(String, primary_key=True)
    facet_name = Column(String, nullable=False, unique=True)
    domain = Column(String)
    subdomain = Column(String)
    scorability = Column(String(20), default="HIGH")  # HIGH | MEDIUM | LOW | NOT_SCORABLE
    scoring_dimension = Column(Text)
    score_anchor_1 = Column(Text)
    score_anchor_3 = Column(Text)
    score_anchor_5 = Column(Text)
    evaluation_strategy = Column(String(20), default="OBSERVE")  # OBSERVE | INFER | SKIP
    batch_group = Column(Integer)
    sensitivity_flag = Column(Boolean, default=False)
    notes = Column(Text)

    scores = relationship("Score", back_populates="facet")


class Conversation(Base):
    __tablename__ = "conversations"

    conversation_id = Column(String, primary_key=True)
    domain = Column(String)
    language = Column(String, default="en")
    scenario_tags = Column(Text)
    total_turns = Column(Integer)
    source = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

    turns = relationship("Turn", back_populates="conversation")
    runs = relationship("EvaluationRun", back_populates="conversation")


class Turn(Base):
    __tablename__ = "turns"
    __table_args__ = (Index("ix_turns_conversation_turn", "conversation_id", "turn_id"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String, ForeignKey("conversations.conversation_id"), nullable=False)
    turn_id = Column(Integer)
    role = Column(String)
    content = Column(Text)
    timestamp = Column(String)

    conversation = relationship("Conversation", back_populates="turns")
    scores = relationship("Score", back_populates="turn")


class Score(Base):
    __tablename__ = "scores"
    __table_args__ = (
        UniqueConstraint("run_id", "turn_id", "facet_id", name="uq_scores_run_turn_facet"),
        Index("ix_scores_run_facet", "run_id", "facet_id"),
        Index("ix_scores_conversation", "conversation_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String, ForeignKey("conversations.conversation_id"), nullable=False)
    turn_id = Column(Integer, ForeignKey("turns.id"), nullable=False)
    facet_id = Column(String, ForeignKey("facets.facet_id"), nullable=False)
    run_id = Column(Integer, ForeignKey("evaluation_runs.id"), nullable=False)

    score = Column(Integer)
    confidence = Column(Float)
    evidence_summary = Column(Text)
    skipped = Column(Boolean, default=False)
    skip_reason = Column(String)

    facet = relationship("Facet", back_populates="scores")
    turn = relationship("Turn", back_populates="scores")
    run = relationship("EvaluationRun", back_populates="scores")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String, ForeignKey("conversations.conversation_id"), nullable=False)
    model_name = Column(String)
    batch_size = Column(Integer)
    total_facets = Column(Integer)
    completed_at = Column(DateTime)
    duration_sec = Column(Float)
    status = Column(String)

    conversation = relationship("Conversation", back_populates="runs")
    scores = relationship("Score", back_populates="run")
