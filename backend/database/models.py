from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


class ConversationRecord(Base):
    __tablename__ = "agent_conversations"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(128), nullable=False, index=True)
    user_id = Column(String(128), nullable=False, default="local-operator")
    role = Column(String(32), nullable=False)  # user | assistant
    query = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    structured_json = Column(Text, nullable=True)
    tools_used = Column(Text, nullable=True)
    sources_json = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    latency_ms = Column(Float, nullable=True)
    token_count = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)

    __table_args__ = (Index("ix_conv_session_created", "session_id", "created_at"),)


class IncidentRecord(Base):
    __tablename__ = "operational_incidents"

    id = Column(Integer, primary_key=True, index=True)
    zone_id = Column(Integer, nullable=True, index=True)
    zone_name = Column(String(128), nullable=False)
    severity = Column(String(32), nullable=False, index=True)  # low | medium | high | critical
    category = Column(String(64), nullable=False)  # traffic | weather | demand | event
    title = Column(String(256), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="active")
    source = Column(String(64), nullable=False, default="system_detector")
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)


class FleetRecommendationRecord(Base):
    __tablename__ = "fleet_recommendations"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(String(64), nullable=False, index=True)
    from_zone_id = Column(Integer, nullable=False)
    from_zone_name = Column(String(128), nullable=False)
    to_zone_id = Column(Integer, nullable=False)
    to_zone_name = Column(String(128), nullable=False)
    drivers_to_move = Column(Integer, nullable=False)
    distance_km = Column(Float, nullable=False)
    estimated_unmet_reduction = Column(Integer, nullable=False)
    explanation = Column(Text, nullable=False)
    approval_status = Column(String(64), nullable=False, default="pending_operator_approval")
    approved_by = Column(String(128), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)


class ToolExecutionLog(Base):
    __tablename__ = "tool_execution_logs"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, index=True)
    session_id = Column(String(128), nullable=True, index=True)
    agent_name = Column(String(64), nullable=False, default="mcp_client")
    tool_name = Column(String(128), nullable=False, index=True)
    arguments_json = Column(Text, nullable=True)
    status = Column(String(32), nullable=False)  # success | error
    latency_ms = Column(Float, nullable=False, default=0.0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)


class EvaluationResultRecord(Base):
    __tablename__ = "ai_evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), nullable=False, index=True)
    scenario_id = Column(String(64), nullable=False)
    scenario_name = Column(String(128), nullable=False)
    retrieval_precision = Column(Float, nullable=False)
    retrieval_recall = Column(Float, nullable=False)
    faithfulness = Column(Float, nullable=False)
    answer_relevance = Column(Float, nullable=False)
    tool_selection_accuracy = Column(Float, nullable=False)
    tool_success = Column(Boolean, nullable=False)
    task_completed = Column(Boolean, nullable=False)
    numerical_accurate = Column(Boolean, nullable=False)
    latency_ms = Column(Float, nullable=False)
    token_count = Column(Integer, nullable=False, default=0)
    estimated_cost_usd = Column(Float, nullable=False, default=0.0)
    used_fallback = Column(Boolean, nullable=False, default=False)
    details_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)


class UserAccount(Base):
    __tablename__ = "user_accounts"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(128), unique=True, nullable=False, index=True)
    role = Column(String(32), nullable=False, default="operator")
    hashed_secret = Column(String(256), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)
