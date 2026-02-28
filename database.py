import os
import datetime
from sqlalchemy import (
    create_engine, event, Column, Integer, String, Float,
    DateTime, Date, ForeignKey, Text, Boolean, Index
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, scoped_session

# Database Configuration: use DATABASE_URL for PostgreSQL (e.g. Render), else SQLite
DB_NAME = "prudence_v6.db"
_DB_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_URL = os.environ.get("DATABASE_URL") or f"sqlite:///{os.path.join(_DB_DIR, DB_NAME)}"
# Render sets DATABASE_URL with postgres://; SQLAlchemy 1.4+ expects postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

Base = declarative_base()

# -------------------------------------------------------------------
# ORM Models
# -------------------------------------------------------------------

class Broker(Base):
    __tablename__ = 'brokers'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    region = Column(String(50), nullable=False)  # Toronto, Ottawa, Hamilton, London, Kitchener
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    tier = Column(String(20), default='Standard')  # Platinum, Gold, Standard
    created_at = Column(DateTime, default=datetime.datetime.now)

    # Relationships
    policies = relationship("Policy", back_populates="broker")
    claims = relationship("Claim", back_populates="broker")

class Policy(Base):
    __tablename__ = 'policies'

    id = Column(Integer, primary_key=True, autoincrement=True)
    policy_number = Column(String(20), unique=True, nullable=False)
    broker_id = Column(Integer, ForeignKey('brokers.id'), nullable=False)
    lob = Column(String(50), nullable=False)
    status = Column(String(20), nullable=False)  # active, expired, cancelled
    effective_date = Column(Date, nullable=False)
    expiry_date = Column(Date, nullable=False)
    premium = Column(Float, nullable=False)
    tiv = Column(Float, nullable=False)  # Total Insured Value
    renewal_premium = Column(Float, nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    # Rating / explanatory variables for inferential analysis and trend drivers
    risk_tier = Column(String(20), nullable=True)           # preferred, standard, substandard
    deductible_tier = Column(String(20), nullable=True)     # low, medium, high
    limit_tier = Column(String(20), nullable=True)         # low, medium, high
    construction_type = Column(String(30), nullable=True) # frame, masonry, fire_resistive
    occupancy_type = Column(String(30), nullable=True)     # office, manufacturing, retail, etc.
    years_in_business = Column(Integer, nullable=True)     # account age 0-20
    loss_history_score = Column(Float, nullable=True)     # 0-100 (higher = worse loss history)
    credit_tier = Column(String(5), nullable=True)         # A, B, C
    territory_risk_score = Column(Float, nullable=True)     # 1-10
    safety_rating = Column(Integer, nullable=True)         # 1-5 (5 = best)

    # Applied rating level codes (factor 1..10) used to compute premium = base_rate * product(differentials)
    rating_level_1 = Column(String(30), nullable=True)
    rating_level_2 = Column(String(30), nullable=True)
    rating_level_3 = Column(String(30), nullable=True)
    rating_level_4 = Column(String(30), nullable=True)
    rating_level_5 = Column(String(30), nullable=True)
    rating_level_6 = Column(String(30), nullable=True)
    rating_level_7 = Column(String(30), nullable=True)
    rating_level_8 = Column(String(30), nullable=True)
    rating_level_9 = Column(String(30), nullable=True)
    rating_level_10 = Column(String(30), nullable=True)

    # Renewals workflow: status, note, audit
    workflow_status = Column(String(30), nullable=True)   # under_review, quoted, approved, referred, declined
    workflow_note = Column(Text, nullable=True)
    workflow_updated_by = Column(String(100), nullable=True)
    workflow_updated_at = Column(DateTime, nullable=True)

    # Data source: 'generated' (data generator) | 'imported' (pipeline import)
    data_source = Column(String(20), nullable=True, default='generated')

    # Relationships
    broker = relationship("Broker", back_populates="policies")
    transactions = relationship("Transaction", back_populates="policy")
    claims = relationship("Claim", back_populates="policy")

    __table_args__ = (
        Index('idx_policies_broker_status_expiry', 'broker_id', 'status', 'expiry_date'),
        # KPI history bulk queries: filter/group by effective_date (GWP aggregation)
        Index('idx_policies_effective_date', 'effective_date'),
        # In-force policy count: effective_date <= end AND expiry_date >= start
        Index('idx_policies_expiry_date', 'expiry_date'),
        # Concentration Risk rule: status + tiv aggregation per broker
        Index('idx_policies_status_tiv', 'status', 'tiv'),
    )

class Transaction(Base):
    __tablename__ = 'transactions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    policy_id = Column(Integer, ForeignKey('policies.id'), nullable=False)
    type = Column(String(20), nullable=False)  # new_business, renewal, endorsement, cancellation
    amount = Column(Float, nullable=False)
    effective_date = Column(Date, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.now)
    data_source = Column(String(20), nullable=True, default='generated')

    policy = relationship("Policy", back_populates="transactions")

    __table_args__ = (
        Index('idx_transactions_effective_date', 'effective_date'),
    )

class CATEvent(Base):
    __tablename__ = 'cat_events'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    event_date = Column(Date, nullable=False)
    region = Column(String(50), nullable=False)
    severity_multiplier = Column(Float, default=3.0)

# -------------------------------------------------------------------
# Rating: LOB, base rates, factors, and differentials (Personal lines)
# -------------------------------------------------------------------
class RatingLOB(Base):
    """Line of business for rating (Personal Auto, Personal Property)."""
    __tablename__ = 'rating_lobs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(30), unique=True, nullable=False)   # personal_auto, personal_property
    name = Column(String(80), nullable=False)
    base_rate = Column(Float, nullable=False, default=500.0)  # base premium before factors
    display_order = Column(Integer, default=0)

    factors = relationship("RatingFactor", back_populates="lob", order_by="RatingFactor.display_order")


class RatingFactor(Base):
    """Rating factor (e.g. Territory, Age) for a LOB."""
    __tablename__ = 'rating_factors'

    id = Column(Integer, primary_key=True, autoincrement=True)
    lob_id = Column(Integer, ForeignKey('rating_lobs.id'), nullable=False)
    factor_name = Column(String(50), nullable=False)
    display_order = Column(Integer, default=0)
    in_algorithm = Column(Boolean, default=True, nullable=False)  # if False, factor not used in premium formula

    lob = relationship("RatingLOB", back_populates="factors")
    levels = relationship("RatingFactorLevel", back_populates="factor", order_by="RatingFactorLevel.id")

    __table_args__ = (Index('idx_rating_factors_lob', 'lob_id'),)


class RatingFactorLevel(Base):
    """Level for a rating factor with its differential (multiplier)."""
    __tablename__ = 'rating_factor_levels'

    id = Column(Integer, primary_key=True, autoincrement=True)
    factor_id = Column(Integer, ForeignKey('rating_factors.id'), nullable=False)
    level_code = Column(String(30), nullable=False)   # e.g. T1, YNG, 500
    level_name = Column(String(80), nullable=False)
    differential = Column(Float, nullable=False, default=1.0)   # multiplier (1.0 = base)

    factor = relationship("RatingFactor", back_populates="levels")

    __table_args__ = (Index('idx_rating_levels_factor', 'factor_id'),)


class ModelRegistry(Base):
    """Versioned model registry entries for indicated rating models."""
    __tablename__ = 'model_registry'

    id = Column(Integer, primary_key=True, autoincrement=True)
    lob_id = Column(Integer, ForeignKey('rating_lobs.id'), nullable=False)
    model_family = Column(String(80), nullable=False, default="indicated_rate")
    outcome_type = Column(String(30), nullable=False)  # frequency, severity, loss_cost, loss_ratio
    version = Column(String(50), nullable=False)
    stage = Column(String(20), nullable=False, default="draft")  # draft, validated, approved, production, retired
    status = Column(String(20), nullable=False, default="active")
    owner = Column(String(100), nullable=True)
    created_by = Column(String(100), nullable=True)
    approved_at = Column(DateTime, nullable=True)
    approved_by = Column(String(100), nullable=True)
    training_data_version = Column(String(120), nullable=True)
    feature_schema_hash = Column(String(64), nullable=True)
    training_window_start = Column(Date, nullable=True)
    training_window_end = Column(Date, nullable=True)
    random_seed = Column(Integer, nullable=True)
    code_version = Column(String(64), nullable=True)
    metadata_json = Column(Text, nullable=True)
    external_system = Column(String(40), nullable=True)
    external_run_id = Column(String(120), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    __table_args__ = (
        Index('idx_model_registry_lob_outcome_stage', 'lob_id', 'outcome_type', 'stage'),
        Index('idx_model_registry_version', 'version'),
    )


class ModelArtifact(Base):
    """Pointers and hashes for serialized model artifacts."""
    __tablename__ = 'model_artifacts'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_registry.id'), nullable=False)
    artifact_type = Column(String(30), nullable=False)  # model, encoder, manifest
    artifact_uri = Column(String(255), nullable=False)
    artifact_hash = Column(String(64), nullable=True)
    serializer_version = Column(String(40), nullable=True)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    __table_args__ = (Index('idx_model_artifacts_model', 'model_id'),)


class ModelApproval(Base):
    """Approval records required for lifecycle promotion."""
    __tablename__ = 'model_approvals'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_registry.id'), nullable=False)
    approval_type = Column(String(30), nullable=False)  # pricing_owner, model_risk
    status = Column(String(20), nullable=False, default="approved")
    approved_by = Column(String(100), nullable=True)
    note = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    __table_args__ = (Index('idx_model_approvals_model_type', 'model_id', 'approval_type'),)


class ModelPromotion(Base):
    """Lifecycle stage transitions with actor and rationale."""
    __tablename__ = 'model_promotions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_registry.id'), nullable=False)
    from_stage = Column(String(20), nullable=True)
    to_stage = Column(String(20), nullable=False)
    promoted_by = Column(String(100), nullable=True)
    reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    __table_args__ = (Index('idx_model_promotions_model_created', 'model_id', 'created_at'),)


class ModelPerformanceSnapshot(Base):
    """Time-series model quality and drift snapshots."""
    __tablename__ = 'model_performance_snapshots'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey('model_registry.id'), nullable=False)
    snapshot_at = Column(DateTime, default=datetime.datetime.utcnow)
    metric_name = Column(String(50), nullable=False)
    metric_value = Column(Float, nullable=True)
    drift_metric_name = Column(String(50), nullable=True)
    drift_metric_value = Column(Float, nullable=True)
    sample_size = Column(Integer, nullable=True)
    segment_key = Column(String(100), nullable=True)
    payload_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    __table_args__ = (
        Index('idx_model_perf_model_snapshot', 'model_id', 'snapshot_at'),
        Index('idx_model_perf_metric', 'metric_name'),
    )


class IndicatedModelRun(Base):
    """One AutoML run for indicated differentials: LOB, outcome, leaderboard, best model."""
    __tablename__ = 'indicated_model_runs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    lob_id = Column(Integer, ForeignKey('rating_lobs.id'), nullable=False)
    model_registry_id = Column(Integer, ForeignKey('model_registry.id'), nullable=True)
    run_group_id = Column(String(64), nullable=True)
    outcome_type = Column(String(30), nullable=False)   # frequency, severity, loss_ratio
    best_blueprint_id = Column(String(80), nullable=True)  # e.g. Poisson GLM, GBM
    metric_name = Column(String(30), nullable=True)      # Gini, RMSE, deviance
    metric_value = Column(Float, nullable=True)
    leaderboard_json = Column(Text, nullable=True)       # JSON list of {blueprint_id, name, metric_name, metric_value, rank}
    data_version_name = Column(String(120), nullable=True)
    feature_schema_hash = Column(String(64), nullable=True)
    training_window_start = Column(Date, nullable=True)
    training_window_end = Column(Date, nullable=True)
    random_seed = Column(Integer, nullable=True)
    code_version = Column(String(64), nullable=True)
    interaction_policy_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)

    __table_args__ = (
        Index('idx_indicated_run_lob', 'lob_id'),
        Index('idx_indicated_run_model', 'model_registry_id'),
        Index('idx_indicated_run_group', 'run_group_id'),
    )


class IndicatedDifferential(Base):
    """Indicated differential per level from the best model in a run."""
    __tablename__ = 'indicated_differentials'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey('indicated_model_runs.id'), nullable=False)
    level_id = Column(Integer, ForeignKey('rating_factor_levels.id'), nullable=False)
    indicated_differential = Column(Float, nullable=False)

    __table_args__ = (Index('idx_indicated_diff_run', 'run_id'), Index('idx_indicated_diff_level', 'level_id'),)


class Trend(Base):
    """Cohort + time-period aggregates for trend analysis. Premium and claims incurred by group and period.
    Integrity: sum(premium_sum) over all rows for a given period_type equals sum(Policy.premium); same for claims."""
    __tablename__ = 'trends'

    id = Column(Integer, primary_key=True, autoincrement=True)
    group_type = Column(String(50), nullable=False)   # e.g. 'lob', 'region', 'broker_tier', 'lob_region'
    group_key = Column(String(100), nullable=False)    # e.g. 'Commercial Property', 'Toronto', 'Platinum'
    period_type = Column(String(20), nullable=False)   # 'daily', 'weekly', 'monthly', 'quarterly'
    period_start = Column(Date, nullable=False)       # start of period (day, week Mon, month 1st, quarter 1st)
    premium_sum = Column(Float, nullable=False, default=0)
    policy_count = Column(Integer, nullable=False, default=0)
    claims_incurred_sum = Column(Float, nullable=False, default=0)
    claim_count = Column(Integer, nullable=False, default=0)

    __table_args__ = (
        Index('idx_trends_group_period', 'group_type', 'period_type', 'period_start'),
    )


class KpiPlan(Base):
    """Plan/target values for KPI inputs per period (quarter). Used for vs Plan comparison on dashboard."""
    __tablename__ = 'kpi_plans'

    id = Column(Integer, primary_key=True, autoincrement=True)
    period_start = Column(Date, nullable=False)
    period_end = Column(Date, nullable=False)
    plan_gwp = Column(Float, nullable=False, default=0)
    plan_policy_count = Column(Integer, nullable=False, default=0)
    plan_claim_count = Column(Integer, nullable=False, default=0)
    plan_incurred = Column(Float, nullable=False, default=0)

    __table_args__ = (Index('idx_kpi_plans_period', 'period_start'),)


class Claim(Base):
    __tablename__ = 'claims'

    id = Column(Integer, primary_key=True, autoincrement=True)
    policy_id = Column(Integer, ForeignKey('policies.id'), nullable=False)
    broker_id = Column(Integer, ForeignKey('brokers.id'), nullable=False)
    claim_number = Column(String(20), unique=True, nullable=False)
    loss_date = Column(Date, nullable=False)
    report_date = Column(Date, nullable=False)
    status = Column(String(20), nullable=False)  # open, closed, reserved
    amount = Column(Float, nullable=False)
    peril = Column(String(50), nullable=False)
    cat_event_id = Column(Integer, ForeignKey('cat_events.id'), nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    data_source = Column(String(20), nullable=True, default='generated')

    policy = relationship("Policy", back_populates="claims")
    broker = relationship("Broker", back_populates="claims")
    cat_event = relationship("CATEvent")

    __table_args__ = (
        Index('idx_claims_broker_loss_date', 'broker_id', 'loss_date'),
        Index('idx_claims_cat_event_id', 'cat_event_id'),
        # KPI history bulk queries: filter/aggregate by loss_date alone (no broker filter)
        Index('idx_claims_loss_date', 'loss_date'),
        # Claim amount queries for Large Loss rule
        Index('idx_claims_amount', 'amount'),
    )

class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False)
    display_name = Column(String(200), nullable=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(30), nullable=False, default='analyst')
    reports_to = Column(Integer, ForeignKey('users.id'), nullable=True)
    territory = Column(String(100), nullable=True)
    binding_limit = Column(Float, nullable=True)
    authority_overrides = Column(Text, nullable=True)  # JSON: per-user action authority overrides
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    manager = relationship("User", remote_side=[id])

    __table_args__ = (
        Index('idx_users_username', 'username'),
        Index('idx_users_role', 'role'),
    )


class AlertQueue(Base):
    __tablename__ = 'alert_queues'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    queue_type = Column(String(30), nullable=False, default='operational')
    target_role = Column(String(30), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)

    __table_args__ = (Index('idx_alert_queues_target_role', 'target_role'),)


class AlertAssignment(Base):
    __tablename__ = 'alert_assignments'

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(Integer, ForeignKey('alerts.id'), nullable=False)
    queue_id = Column(Integer, ForeignKey('alert_queues.id'), nullable=True)
    assigned_to = Column(Integer, ForeignKey('users.id'), nullable=True)
    assigned_by = Column(String(100), nullable=True)
    escalation_type = Column(String(30), nullable=True)
    assigned_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)

    alert = relationship("Alert", backref="assignment_history")
    queue = relationship("AlertQueue")
    user = relationship("User")

    __table_args__ = (
        Index('idx_alert_assignments_alert', 'alert_id'),
        Index('idx_alert_assignments_user', 'assigned_to'),
    )


class Moratorium(Base):
    __tablename__ = 'moratoriums'

    id = Column(Integer, primary_key=True, autoincrement=True)
    territory = Column(String(100), nullable=False)
    initiated_by = Column(String(100), nullable=False)
    reason = Column(Text, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)

    __table_args__ = (Index('idx_moratoriums_territory', 'territory'),)


class SurveillanceRule(Base):
    __tablename__ = 'surveillance_rules'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    metric = Column(String(50), nullable=False)
    operator = Column(String(5), nullable=False)
    threshold = Column(Float, nullable=False)
    severity = Column(String(10), nullable=False)
    complexity_score = Column(Integer, default=1, nullable=False)  # 1-5: baseline complexity copied to generated alerts
    financial_impact_tier = Column(String(10), default='low', nullable=False)  # low|medium|high|critical
    is_active = Column(Boolean, default=True)
    # Active period: both null = in perpetuity; otherwise rule runs only when today is in [active_from, active_until]
    active_from = Column(Date, nullable=True)
    active_until = Column(Date, nullable=True)

class Alert(Base):
    __tablename__ = 'alerts'

    id = Column(Integer, primary_key=True, autoincrement=True)
    rule_id = Column(Integer, ForeignKey('surveillance_rules.id'), nullable=False)
    broker_id = Column(Integer, ForeignKey('brokers.id'), nullable=True)
    policy_id = Column(Integer, ForeignKey('policies.id'), nullable=True)
    severity = Column(String(10), nullable=False)
    title = Column(String(200), nullable=False)
    detail = Column(Text, nullable=False)
    status = Column(String(20), default='open')
    resolution_note = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)
    resolved_at = Column(DateTime, nullable=True)
    acknowledged_at = Column(DateTime, nullable=True)  # When status moved to in_progress (for MTTA)
    metadata_ = Column('metadata', Text, nullable=True)  # JSON: headline, impact, method, contributions, fan_chart, drill_down
    feedback_helpful = Column(Integer, nullable=True)   # 1 = thumbs up, -1 = thumbs down (for Feedback Loop Score)
    outcome_type = Column(String(20), nullable=True)    # 'noise' | 'critical' (for FPR / Precision)
    assigned_to = Column(String(100), nullable=True)
    due_date = Column(Date, nullable=True)
    triage_category = Column(String(30), nullable=True)  # open, false_positive, deferred, escalated
    snoozed_until = Column(DateTime, nullable=True)
    complexity_score = Column(Float, nullable=True)
    financial_exposure = Column(Float, nullable=True)
    priority_score = Column(Float, nullable=True)
    escalation_level = Column(Integer, default=0, nullable=False)
    current_queue_id = Column(Integer, ForeignKey('alert_queues.id'), nullable=True)
    requires_moratorium = Column(Boolean, default=False, nullable=False)

    rule = relationship("SurveillanceRule")
    broker = relationship("Broker")
    policy = relationship("Policy")
    current_queue = relationship("AlertQueue")

    __table_args__ = (
        Index('idx_alerts_status_severity', 'status', 'severity'),
        Index('idx_alerts_rule_created', 'rule_id', 'created_at'),
        # Deduplication queries: rule_id + status (no date filter)
        Index('idx_alerts_rule_status', 'rule_id', 'status'),
        # Bell-notification query: status + snoozed_until
        Index('idx_alerts_created_at', 'created_at'),
    )


class KpiHistory(Base):
    """Time series of portfolio-level KPIs by period for BSTS, Mahalanobis, and CUSUM detection."""
    __tablename__ = 'kpi_history'

    id = Column(Integer, primary_key=True, autoincrement=True)
    period_start = Column(Date, nullable=False)
    period_end = Column(Date, nullable=False)
    gwp = Column(Float, nullable=False, default=0)
    policy_count = Column(Integer, nullable=False, default=0)
    claim_count = Column(Integer, nullable=False, default=0)
    incurred = Column(Float, nullable=False, default=0)
    severity = Column(Float, nullable=False, default=0)
    frequency = Column(Float, nullable=False, default=0)  # claims per 100 policies
    avg_premium = Column(Float, nullable=False, default=0)
    loss_ratio = Column(Float, nullable=False, default=0)  # incurred/gwp * 100

    __table_args__ = (
        Index('idx_kpi_history_period', 'period_start', 'period_end'),
    )


class AuditLog(Base):
    """Audit trail for key actions (login, config change, data generation, etc.)."""
    __tablename__ = 'audit_log'

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    username = Column(String(100), nullable=True)
    action = Column(String(100), nullable=False)
    detail = Column(Text, nullable=True)
    ip = Column(String(45), nullable=True)

    __table_args__ = (Index('idx_audit_log_created', 'created_at'),)


class ApiKey(Base):
    """API keys for programmatic access (key stored as hash). scopes: JSON array e.g. ['read:kpi','write:data']."""
    __tablename__ = 'api_keys'

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_hash = Column(String(128), nullable=False, unique=True)
    name = Column(String(100), nullable=False)
    scopes = Column(Text, nullable=True)   # JSON array: read:kpi, write:data, read:alerts, admin
    request_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    last_used_at = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)

    __table_args__ = (Index('idx_api_keys_key_hash', 'key_hash'),)


class RatingChangeAudit(Base):
    """Audit trail for rating structure changes (base rate, differentials, in_algorithm)."""
    __tablename__ = 'rating_change_audit'

    id = Column(Integer, primary_key=True, autoincrement=True)
    changed_at = Column(DateTime, default=datetime.datetime.utcnow)
    changed_by = Column(String(100), nullable=True)
    change_type = Column(String(30), nullable=False)   # base_rate, differential, in_algorithm, apply_proposed
    lob_id = Column(Integer, ForeignKey('rating_lobs.id'), nullable=True)
    factor_id = Column(Integer, ForeignKey('rating_factors.id'), nullable=True)
    level_id = Column(Integer, ForeignKey('rating_factor_levels.id'), nullable=True)
    old_value = Column(Text, nullable=True)
    new_value = Column(Text, nullable=True)
    payload = Column(Text, nullable=True)   # JSON for bulk apply

    __table_args__ = (Index('idx_rating_audit_changed_at', 'changed_at'),)


class SurveillanceRun(Base):
    """One surveillance run: timestamp, counts per rule, total alerts created (for run history)."""
    __tablename__ = 'surveillance_runs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_at = Column(DateTime, default=datetime.datetime.utcnow)
    alerts_created = Column(Integer, default=0)
    from_smart = Column(Integer, default=0)
    rule_counts_json = Column(Text, nullable=True)   # JSON { rule_id: count }
    duration_seconds = Column(Float, nullable=True)

    __table_args__ = (Index('idx_surveillance_runs_run_at', 'run_at'),)


class SavedScenario(Base):
    """What-if scenarios for Scorecard (name + KPI overrides / rate scenario payload)."""
    __tablename__ = 'saved_scenarios'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    payload = Column(Text, nullable=True)   # JSON: overrides or scenario config
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    created_by = Column(String(100), nullable=True)


class ScheduledReport(Base):
    """Scheduled report (Insights export): frequency, recipients, next run."""
    __tablename__ = 'scheduled_reports'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    report_type = Column(String(50), default='insights')
    frequency = Column(String(20), nullable=False)   # daily, weekly, monthly
    recipients = Column(Text, nullable=True)        # JSON array of emails
    last_run_at = Column(DateTime, nullable=True)
    next_run_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    is_active = Column(Boolean, default=True)


# -------------------------------------------------------------------
# Meeting Cadence & Decision Log
# -------------------------------------------------------------------
class DecisionLog(Base):
    """Decision log entries linked to KPIs, objectives, alerts."""
    __tablename__ = 'decision_log'

    id = Column(Integer, primary_key=True, autoincrement=True)
    cadence = Column(String(20), nullable=False)  # weekly, monthly, quarterly, annual
    meeting_date = Column(Date, nullable=False)
    title = Column(String(200), nullable=False)
    decision = Column(Text, nullable=True)
    owner = Column(String(100), nullable=True)
    due_date = Column(Date, nullable=True)
    status = Column(String(20), nullable=False, default='open')  # open, in_progress, completed, deferred
    linked_kpi_code = Column(String(80), nullable=True)
    linked_objective_id = Column(Integer, ForeignKey('objectives.id'), nullable=True)
    linked_alert_id = Column(Integer, ForeignKey('alerts.id'), nullable=True)
    created_by = Column(String(100), nullable=True)

    __table_args__ = (Index('idx_decisions_meeting_date', 'meeting_date'),)


# -------------------------------------------------------------------
# Enterprise Monitoring Framework: Balanced Scorecard (extended KPIs)
# -------------------------------------------------------------------
class ScorecardKpi(Base):
    """KPI definitions for non-computed (extended) KPIs. Built-in insurance KPIs stay in _calc_metrics()."""
    __tablename__ = 'scorecard_kpis'

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(80), unique=True, nullable=False)   # e.g. nps, employee_retention
    name = Column(String(120), nullable=False)
    perspective = Column(String(30), nullable=False)  # financial, customer, internal_process, learning_growth
    format_type = Column(String(20), nullable=False, default='number')  # currency, number, percent, days
    up_is_bad = Column(Boolean, default=False, nullable=False)
    formula_display = Column(String(200), nullable=True)
    data_source = Column(String(30), nullable=True)   # computed, manual, imported
    display_order = Column(Integer, default=0)
    is_active = Column(Boolean, default=True, nullable=False)

    values = relationship("ScorecardKpiValue", back_populates="kpi", order_by="ScorecardKpiValue.period_start")

    __table_args__ = (Index('idx_scorecard_kpis_code', 'code'), Index('idx_scorecard_kpis_perspective', 'perspective'),)


class ScorecardKpiValue(Base):
    """Time-series actuals + targets for extended scorecard KPIs."""
    __tablename__ = 'scorecard_kpi_values'

    id = Column(Integer, primary_key=True, autoincrement=True)
    kpi_id = Column(Integer, ForeignKey('scorecard_kpis.id'), nullable=False)
    period_start = Column(Date, nullable=False)
    period_end = Column(Date, nullable=False)
    actual = Column(Float, nullable=True)
    target = Column(Float, nullable=True)
    prior_year = Column(Float, nullable=True)
    entered_by = Column(String(100), nullable=True)
    entered_at = Column(DateTime, default=datetime.datetime.utcnow)

    kpi = relationship("ScorecardKpi", back_populates="values")

    __table_args__ = (Index('idx_scorecard_kpi_values_kpi_period', 'kpi_id', 'period_start'),)


class SPCConfig(Base):
    """Per-KPI control chart configuration for SPC (Western Electric / Nelson rules)."""
    __tablename__ = 'spc_configs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    kpi_code = Column(String(80), nullable=False)   # built-in KPI name or ScorecardKpi.code
    chart_type = Column(String(20), nullable=False, default='individuals')  # xbar, individuals, mr, cusum
    baseline_start = Column(Date, nullable=True)
    baseline_end = Column(Date, nullable=True)
    center_line = Column(Float, nullable=True)   # auto-computed if null
    ucl = Column(Float, nullable=True)
    lcl = Column(Float, nullable=True)
    sigma_multiplier = Column(Float, default=3.0, nullable=False)
    enable_western_electric = Column(Boolean, default=True, nullable=False)
    enable_nelson = Column(Boolean, default=True, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    __table_args__ = (Index('idx_spc_configs_kpi_code', 'kpi_code'),)


# -------------------------------------------------------------------
# OKRs (Objectives and Key Results)
# -------------------------------------------------------------------
class Objective(Base):
    """Quarterly objective (OKR)."""
    __tablename__ = 'objectives'

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    quarter = Column(String(10), nullable=False)   # e.g. 2026-Q1
    year = Column(Integer, nullable=True)
    owner = Column(String(100), nullable=True)
    status = Column(String(20), default='draft', nullable=False)   # draft, active, completed, abandoned
    confidence_pct = Column(Integer, nullable=True)

    key_results = relationship("KeyResult", back_populates="objective", order_by="KeyResult.display_order")

    __table_args__ = (Index('idx_objectives_quarter', 'quarter'),)


class KeyResult(Base):
    """Key result for an objective. scorecard_kpi_code is soft link to built-in KPI name or ScorecardKpi.code."""
    __tablename__ = 'key_results'

    id = Column(Integer, primary_key=True, autoincrement=True)
    objective_id = Column(Integer, ForeignKey('objectives.id'), nullable=False)
    title = Column(String(200), nullable=False)
    metric_type = Column(String(30), nullable=True)
    target_value = Column(Float, nullable=True)
    current_value = Column(Float, nullable=True)
    start_value = Column(Float, nullable=True)
    unit = Column(String(20), nullable=True)
    scorecard_kpi_code = Column(String(80), nullable=True)   # soft link to KPI
    display_order = Column(Integer, default=0)
    grade = Column(Float, nullable=True)   # 0.0–1.0
    status = Column(String(20), nullable=True)   # on_track, at_risk, behind, completed
    notes = Column(Text, nullable=True)

    objective = relationship("Objective", back_populates="key_results")

    __table_args__ = (Index('idx_key_results_objective', 'objective_id'),)


# -------------------------------------------------------------------
# SLOs (Service Level Objectives) & Error Budgets
# -------------------------------------------------------------------
class SLO(Base):
    """Service Level Objective tracking error budget burn against a KPI."""
    __tablename__ = 'slos'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(200), nullable=False)
    kpi_code = Column(String(80), nullable=False)  # built-in KPI name or ScorecardKpi.code
    target_value = Column(Float, nullable=False)
    operator = Column(String(5), nullable=False, default="<=")  # <=, >=, <, >
    error_budget_pct = Column(Float, nullable=False, default=100.0)
    measurement_window_days = Column(Integer, nullable=False, default=30)
    current_burn_pct = Column(Float, nullable=True)
    freeze_threshold_pct = Column(Float, nullable=False, default=100.0)
    is_frozen = Column(Boolean, nullable=False, default=False)
    last_evaluated_at = Column(DateTime, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)

    __table_args__ = (Index('idx_slos_kpi_code', 'kpi_code'),)


# -------------------------------------------------------------------
# Hoshin Kanri Objectives
# -------------------------------------------------------------------
class HoshinObjective(Base):
    """Cascading Hoshin Kanri objective (company → department → team → individual)."""
    __tablename__ = 'hoshin_objectives'

    id = Column(Integer, primary_key=True, autoincrement=True)
    parent_id = Column(Integer, ForeignKey('hoshin_objectives.id'), nullable=True)
    level = Column(String(20), nullable=False)  # company, department, team, individual
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    owner = Column(String(100), nullable=True)
    department = Column(String(100), nullable=True)
    quarter = Column(String(10), nullable=False)  # e.g. 2026-Q1
    status = Column(String(20), nullable=False, default='proposed')  # proposed, negotiating, agreed, in_progress, completed
    linked_objective_id = Column(Integer, ForeignKey('objectives.id'), nullable=True)
    linked_kpi_code = Column(String(80), nullable=True)  # soft link to KPI
    catchball_notes = Column(Text, nullable=True)  # JSON array: [{from,to,note,timestamp}]

    parent = relationship("HoshinObjective", remote_side=[id])

    __table_args__ = (Index('idx_hoshin_quarter', 'quarter'),)


# -------------------------------------------------------------------
# RAG Knowledge Base
# -------------------------------------------------------------------
class KnowledgeDocument(Base):
    """Ingested knowledge document (PDF/Word/HTML/Text)."""
    __tablename__ = 'knowledge_documents'

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    source_type = Column(String(20), nullable=False)  # pdf, word, html, text
    content_hash = Column(String(64), nullable=False, unique=True)
    chunk_count = Column(Integer, nullable=False, default=0)
    status = Column(String(20), nullable=False, default="pending")  # pending, processing, indexed, error
    error_message = Column(Text, nullable=True)
    uploaded_by = Column(String(100), nullable=True)

    __table_args__ = (Index('idx_knowledge_documents_hash', 'content_hash'),)


class KnowledgeChunk(Base):
    """Text chunk plus embedding reference."""
    __tablename__ = 'knowledge_chunks'

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('knowledge_documents.id'), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=True)
    embedding_id = Column(String(100), nullable=True)  # reference into vector store (if used)
    # JSON-encoded float list (persisted embedding for SQLite fallback and Postgres without pgvector)
    embedding_blob = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)

    __table_args__ = (Index('idx_knowledge_chunks_doc_idx', 'document_id', 'chunk_index'),)


# -------------------------------------------------------------------
# Data Import
# -------------------------------------------------------------------
class ImportJob(Base):
    """Metadata for one import execution."""
    __tablename__ = 'import_jobs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    source_type = Column(String(30), nullable=False)  # csv, excel, databricks, snowflake
    source_ref = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    created_by = Column(String(100), nullable=True)
    # Async pipeline states: PENDING / ANALYZING / MAPPING / COMPLETED / FAILED
    # Legacy sync states also accepted: completed, error
    status = Column(String(20), nullable=False, default="completed")
    step_progress = Column(Integer, nullable=False, default=0)   # 0–100
    mapped_columns_json = Column(Text, nullable=True)             # JSON {raw_col: standard_col}
    row_count = Column(Integer, nullable=False, default=0)
    variable_count = Column(Integer, nullable=False, default=0)
    options_json = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)

    rows = relationship("ImportRow", back_populates="job", cascade="all, delete-orphan")
    logs = relationship("ImportLog", back_populates="job", cascade="all, delete-orphan")

    __table_args__ = (
        Index('idx_import_jobs_created_at', 'created_at'),
        Index('idx_import_jobs_source_type', 'source_type'),
        Index('idx_import_jobs_status', 'status'),
    )


class ImportRow(Base):
    """Long-form imported row values."""
    __tablename__ = 'import_rows'

    id = Column(Integer, primary_key=True, autoincrement=True)
    import_job_id = Column(Integer, ForeignKey('import_jobs.id'), nullable=False)
    row_ord = Column(Integer, nullable=False)
    variable = Column(String(255), nullable=False)
    value = Column(Text, nullable=True)
    period = Column(String(100), nullable=True)
    entity_id = Column(String(255), nullable=True)

    job = relationship("ImportJob", back_populates="rows")

    __table_args__ = (
        Index('idx_import_rows_job_variable', 'import_job_id', 'variable'),
        Index('idx_import_rows_job_row_ord', 'import_job_id', 'row_ord'),
    )


class PipelineResult(Base):
    """Persisted output of one completed pipeline run (local SQLite target)."""
    __tablename__ = 'pipeline_results'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, unique=True)
    import_job_id = Column(Integer, ForeignKey('import_jobs.id'), nullable=True)
    run_at = Column(DateTime, default=datetime.datetime.utcnow)
    shape_type = Column(String(30), nullable=True)
    grain = Column(String(60), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    attribute_count = Column(Integer, nullable=False, default=0)
    mapped_count = Column(Integer, nullable=False, default=0)
    import_verdict = Column(String(10), nullable=True)
    # Final cleansed DataFrame as JSON rows (capped at 10 000 rows)
    cleansed_data_json = Column(Text, nullable=True)

    __table_args__ = (
        Index('idx_pipeline_results_run_id', 'run_id'),
        Index('idx_pipeline_results_job_id', 'import_job_id'),
    )


class PipelineTablePromotion(Base):
    """Current-version marker for an output table type."""
    __tablename__ = 'pipeline_table_promotions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    table_type = Column(String(120), nullable=False)      # e.g. rating_factor_territory
    table_type_label = Column(String(200), nullable=True) # human-friendly label
    table_name = Column(String(255), nullable=False)      # output table name
    run_id = Column(String(64), nullable=False)
    source_id = Column(String(64), nullable=True)
    promoted_at = Column(DateTime, default=datetime.datetime.utcnow)
    is_current = Column(Boolean, default=True, nullable=False)

    __table_args__ = (
        Index('idx_pipeline_promotions_type_current', 'table_type', 'is_current'),
        Index('idx_pipeline_promotions_run', 'run_id'),
    )


class ImportLog(Base):
    """Step-level audit log for import pipeline events."""
    __tablename__ = 'import_logs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    import_job_id = Column(Integer, ForeignKey('import_jobs.id'), nullable=True)
    preview_id = Column(String(64), nullable=True)
    event = Column(String(80), nullable=False)
    level = Column(String(10), nullable=False, default="info")  # info, warning, error
    message = Column(Text, nullable=False)
    payload_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    created_by = Column(String(100), nullable=True)

    job = relationship("ImportJob", back_populates="logs")

    __table_args__ = (
        Index('idx_import_logs_job_created', 'import_job_id', 'created_at'),
        Index('idx_import_logs_preview_created', 'preview_id', 'created_at'),
    )


class PipelineRunState(Base):
    """
    SQLite-backed run state for the v4 6-stage pipeline.

    Replaces the in-memory _RUN_REGISTRY dict to survive process restarts
    and support two long-lived pause points (guardrail + modelling).

    state_json stores the full run dict serialized as JSON.
    """
    __tablename__ = 'pipeline_run_states'

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, unique=True)
    status = Column(String(20), nullable=False, default="pending")
    state_json = Column(Text, nullable=True)       # full run dict as JSON
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow,
                        onupdate=datetime.datetime.utcnow)

    __table_args__ = (
        Index('idx_pipeline_run_states_run_id', 'run_id'),
        Index('idx_pipeline_run_states_status', 'status'),
    )


# -------------------------------------------------------------------
# Database Initialization
# -------------------------------------------------------------------

_engine = None
_Session = None


def get_engine():
    """Return the single shared engine (cached)."""
    global _engine
    if _engine is None:
        kwargs = {}
        if "sqlite" in DATABASE_URL:
            kwargs["connect_args"] = {"check_same_thread": False}
        else:
            kwargs["pool_pre_ping"] = True
            kwargs["pool_size"] = 10
            kwargs["max_overflow"] = 20
            kwargs["pool_timeout"] = 60
            kwargs["pool_recycle"] = 300
        _engine = create_engine(DATABASE_URL, **kwargs)
        if "sqlite" in DATABASE_URL:
            @event.listens_for(_engine, "connect")
            def _set_sqlite_pragma(dbapi_conn, connection_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.close()
    return _engine


def get_session():
    """
    Return the current request-scoped session when inside a Flask request (g.db),
    otherwise a new session for CLI/scripts. Use this in services and routes
    instead of holding a long-lived session.
    """
    global _Session
    if _Session is None:
        _Session = sessionmaker(bind=get_engine())
    try:
        from flask import has_request_context, g
        if has_request_context() and getattr(g, "db", None) is not None:
            return g.db
    except RuntimeError:
        pass
    return _Session()


def get_session_factory():
    """Return the sessionmaker (for Flask g.db = factory()). Ensures init_db has run."""
    global _Session
    if _Session is None:
        init_db()
    return _Session


def check_connection():
    """Open a short-lived session, run a trivial query, close. For health checks."""
    from sqlalchemy import text
    sess = get_session_factory()()
    try:
        sess.execute(text("SELECT 1"))
    finally:
        sess.close()


# Legacy migration functions removed. Schema changes are now managed by Alembic:
#   alembic revision --autogenerate -m "description"
#   alembic upgrade head


def seed_scorecard_defaults(session):
    """Seed ~8 additional extended KPIs for balanced scorecard (non-built-in)."""
    if session.query(ScorecardKpi).count() > 0:
        return
    defaults = [
        ("nps", "Net Promoter Score", "customer", "percent", True, "Survey NPS", "manual", 10),
        ("customer_satisfaction", "Customer Satisfaction (CSAT)", "customer", "percent", True, "Survey CSAT", "manual", 20),
        ("employee_retention", "Employee Retention Rate", "learning_growth", "percent", True, "1 - (leavers/headcount)", "manual", 30),
        ("training_hours", "Training Hours per FTE", "learning_growth", "number", False, "Total training hours / FTE", "manual", 40),
        ("claims_cycle_days", "Claims Cycle Time (days)", "internal_process", "days", True, "Avg days to close claim", "computed", 50),
        ("quote_to_bind_ratio", "Quote-to-Bind Ratio", "internal_process", "percent", False, "Bound / Quotes", "manual", 60),
        ("operating_expense_ratio", "Operating Expense Ratio", "financial", "percent", True, "OpEx / Revenue", "manual", 70),
        ("renewal_retention_rate", "Renewal Retention Rate", "customer", "percent", False, "Renewed / Expiring", "computed", 80),
    ]
    for code, name, perspective, format_type, up_is_bad, formula_display, data_source, display_order in defaults:
        session.add(ScorecardKpi(
            code=code, name=name, perspective=perspective, format_type=format_type,
            up_is_bad=up_is_bad, formula_display=formula_display, data_source=data_source,
            display_order=display_order, is_active=True
        ))
    session.commit()


def seed_rating_defaults(session):
    """Seed rating_lobs, rating_factors, rating_factor_levels with Personal Auto and Personal Property and 10 factors each."""
    if session.query(RatingLOB).count() > 0:
        return
    # Personal Auto
    lob_auto = RatingLOB(code="personal_auto", name="Personal Auto", base_rate=450.0, display_order=1)
    session.add(lob_auto)
    session.flush()
    _seed_personal_auto_factors(session, lob_auto.id)
    # Personal Property
    lob_prop = RatingLOB(code="personal_property", name="Personal Property", base_rate=550.0, display_order=2)
    session.add(lob_prop)
    session.flush()
    _seed_personal_property_factors(session, lob_prop.id)
    session.commit()


def _seed_personal_auto_factors(session, lob_id):
    factors_levels = [
        ("Territory", [
            ("T1", "Urban core", 1.35), ("T2", "Suburban", 1.05), ("T3", "Rural", 0.85), ("T4", "Exurban", 0.92),
        ]),
        ("Driver age", [
            ("YNG", "Under 25", 1.55), ("MID", "25-64", 1.0), ("SEN", "65+", 1.12),
        ]),
        ("Vehicle year", [
            ("NEW", "0-2 years", 1.15), ("MID", "3-7 years", 1.0), ("OLD", "8+ years", 0.88),
        ]),
        ("Deductible", [
            ("250", "$250", 1.22), ("500", "$500", 1.0), ("1000", "$1,000", 0.85), ("2000", "$2,000", 0.72),
        ]),
        ("Coverage limit", [
            ("100", "100/300", 0.82), ("250", "250/500", 1.0), ("500", "500/500", 1.18), ("1000", "1M CSL", 1.35),
        ]),
        ("Credit tier", [
            ("A", "Excellent", 0.78), ("B", "Good", 0.95), ("C", "Fair", 1.12), ("D", "Below", 1.35),
        ]),
        ("Prior claims", [
            ("0", "None", 0.88), ("1", "One", 1.0), ("2", "Two", 1.25), ("3+", "Three+", 1.55),
        ]),
        ("Gender", [
            ("M", "Male", 1.05), ("F", "Female", 0.97), ("X", "Non-binary", 1.0),
        ]),
        ("Marital status", [
            ("S", "Single", 1.08), ("M", "Married", 0.92), ("O", "Other", 1.0),
        ]),
        ("Usage", [
            ("P", "Pleasure", 0.88), ("C", "Commute", 1.0), ("B", "Business", 1.28),
        ]),
    ]
    for order, (fname, levels) in enumerate(factors_levels, 1):
        f = RatingFactor(lob_id=lob_id, factor_name=fname, display_order=order)
        session.add(f)
        session.flush()
        for code, lname, diff in levels:
            session.add(RatingFactorLevel(factor_id=f.id, level_code=code, level_name=lname, differential=diff))


def _seed_personal_property_factors(session, lob_id):
    factors_levels = [
        ("Territory", [
            ("T1", "High hazard", 1.42), ("T2", "Moderate", 1.05), ("T3", "Low", 0.82),
        ]),
        ("Construction", [
            ("FR", "Frame", 1.25), ("MS", "Masonry", 1.0), ("FRM", "Fire resistive", 0.82),
        ]),
        ("Age of home", [
            ("NEW", "0-10 years", 0.92), ("MID", "11-30", 1.0), ("OLD", "31+", 1.12),
        ]),
        ("Deductible", [
            ("500", "$500", 1.15), ("1000", "$1,000", 1.0), ("2500", "$2,500", 0.88), ("5000", "$5,000", 0.75),
        ]),
        ("Dwelling limit", [
            ("200", "200k", 0.75), ("350", "350k", 0.92), ("500", "500k", 1.0), ("750", "750k+", 1.18),
        ]),
        ("Credit tier", [
            ("A", "Excellent", 0.82), ("B", "Good", 0.98), ("C", "Fair", 1.1), ("D", "Below", 1.28),
        ]),
        ("Prior claims", [
            ("0", "None", 0.9), ("1", "One", 1.0), ("2", "Two", 1.2), ("3+", "Three+", 1.45),
        ]),
        ("Roof type", [
            ("AS", "Asphalt", 1.0), ("MT", "Metal", 0.92), ("FL", "Flat", 1.18),
        ]),
        ("Protection class", [
            ("1-3", "Best", 0.88), ("4-6", "Average", 1.0), ("7-10", "Poor", 1.22),
        ]),
        ("Occupancy", [
            ("PR", "Primary", 1.0), ("2ND", "Secondary", 1.15), ("VAC", "Vacant", 1.35),
        ]),
    ]
    for order, (fname, levels) in enumerate(factors_levels, 1):
        f = RatingFactor(lob_id=lob_id, factor_name=fname, display_order=order)
        session.add(f)
        session.flush()
        for code, lname, diff in levels:
            session.add(RatingFactorLevel(factor_id=f.id, level_code=code, level_name=lname, differential=diff))


def _ensure_import_job_columns(engine):
    """Add new async-pipeline columns to import_jobs for existing SQLite databases."""
    from sqlalchemy import text, inspect as sa_inspect
    try:
        cols = {c["name"] for c in sa_inspect(engine).get_columns("import_jobs")}
        with engine.connect() as conn:
            if "step_progress" not in cols:
                conn.execute(text(
                    "ALTER TABLE import_jobs ADD COLUMN step_progress INTEGER NOT NULL DEFAULT 0"
                ))
            if "mapped_columns_json" not in cols:
                conn.execute(text(
                    "ALTER TABLE import_jobs ADD COLUMN mapped_columns_json TEXT"
                ))
            conn.commit()
    except Exception as exc:
        __import__("logging").getLogger(__name__).warning(
            "_ensure_import_job_columns: %s", exc
        )


def _migrate_surveillance_rule_columns(engine):
    """Ensure new SurveillanceRule columns exist and backfill defaults for existing rows."""
    from sqlalchemy import text, inspect
    try:
        ins = inspect(engine)
        cols = {c['name'] for c in ins.get_columns('surveillance_rules')}
        with engine.connect() as conn:
            if 'complexity_score' not in cols:
                conn.execute(text("ALTER TABLE surveillance_rules ADD COLUMN complexity_score INTEGER NOT NULL DEFAULT 1"))
            if 'financial_impact_tier' not in cols:
                conn.execute(text("ALTER TABLE surveillance_rules ADD COLUMN financial_impact_tier VARCHAR(10) NOT NULL DEFAULT 'low'"))
            conn.commit()
    except Exception as e:
        __import__("logging").getLogger(__name__).warning("surveillance_rules migration failed: %s", e)


def _migrate_user_authority_column(engine):
    """Ensure authority_overrides column exists on users table."""
    from sqlalchemy import text, inspect
    try:
        ins = inspect(engine)
        cols = {c['name'] for c in ins.get_columns('users')}
        if 'authority_overrides' not in cols:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE users ADD COLUMN authority_overrides TEXT"))
                conn.commit()
    except Exception as e:
        __import__("logging").getLogger(__name__).warning("users authority migration failed: %s", e)


def _migrate_pipeline_results_table(engine):
    """Create pipeline_results table if it doesn't exist (for pre-existing databases)."""
    from sqlalchemy import text, inspect
    try:
        ins = inspect(engine)
        if 'pipeline_results' not in ins.get_table_names():
            Base.metadata.tables['pipeline_results'].create(engine)
    except Exception as exc:
        __import__("logging").getLogger(__name__).warning(
            "_migrate_pipeline_results_table: %s", exc
        )


def _migrate_pipeline_promotions_table(engine):
    """Create pipeline_table_promotions table if it doesn't exist."""
    from sqlalchemy import inspect
    try:
        ins = inspect(engine)
        if 'pipeline_table_promotions' not in ins.get_table_names():
            Base.metadata.tables['pipeline_table_promotions'].create(engine)
    except Exception as exc:
        __import__("logging").getLogger(__name__).warning(
            "_migrate_pipeline_promotions_table: %s", exc
        )


def init_db():
    """Create tables, seed defaults, and stamp Alembic so migrations aren't re-run."""
    global _Session
    engine = get_engine()
    Base.metadata.create_all(engine)
    _ensure_import_job_columns(engine)
    _migrate_surveillance_rule_columns(engine)
    _migrate_user_authority_column(engine)
    _migrate_pipeline_results_table(engine)
    _migrate_pipeline_promotions_table(engine)
    _stamp_alembic_head(engine)
    if _Session is None:
        _Session = sessionmaker(bind=engine)
    session = _Session()
    try:
        seed_rating_defaults(session)
        seed_scorecard_defaults(session)
    except Exception as e:
        session.rollback()
        __import__("logging").getLogger(__name__).warning("seed defaults failed: %s", e)
    finally:
        session.close()


def _stamp_alembic_head(engine):
    """Ensure alembic_version reflects current head so alembic upgrade is a no-op."""
    from sqlalchemy import text, inspect
    _ALEMBIC_HEAD = "20260219_0001"
    try:
        ins = inspect(engine)
        with engine.connect() as conn:
            if "alembic_version" not in ins.get_table_names():
                conn.execute(text(
                    "CREATE TABLE alembic_version "
                    "(version_num VARCHAR(32) NOT NULL, "
                    "CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num))"
                ))
            existing = conn.execute(text("SELECT version_num FROM alembic_version")).fetchone()
            if not existing:
                conn.execute(text(f"INSERT INTO alembic_version (version_num) VALUES ('{_ALEMBIC_HEAD}')"))
            conn.commit()
    except Exception:
        pass


def log_audit(session, action: str, username: str = None, detail: str = None, ip: str = None):
    """Append an audit log entry. Caller should commit if needed."""
    try:
        session.add(AuditLog(username=username, action=action, detail=detail, ip=ip))
        session.commit()
    except Exception as e:
        session.rollback()
        __import__("logging").getLogger(__name__).warning("log_audit failed: %s", e)