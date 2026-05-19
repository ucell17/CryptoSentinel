"""
Data models for CryptoSentinel multi-agent system.
Pydantic models for all data flowing between agents in the pipeline.
"""
from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class SignalSource(str, Enum):
    TWITTER = "twitter"
    TELEGRAM = "telegram"
    RSS = "rss"
    ONCHAIN = "onchain"
    REDDIT = "reddit"


class SentimentLevel(str, Enum):
    VERY_BULLISH = "very_bullish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    VERY_BEARISH = "very_bearish"


class RiskLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    SAFE = "safe"


class AlertPriority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class NarrativeType(str, Enum):
    EMERGING = "emerging"
    TRENDING = "trending"
    DECLINING = "declining"
    CYCLICAL = "cyclical"


# --- Scout Agent Models ---

class RawSignal(BaseModel):
    """Raw signal from scout agent data sources."""
    id: str
    source: SignalSource
    content: str
    author: str
    timestamp: datetime
    url: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    raw_tokens: int = 0
    language: str = "en"
    engagement_score: float = 0.0
    mentions: list[str] = Field(default_factory=list)


class ScanResult(BaseModel):
    """Result of a single scan cycle from the scout agent."""
    cycle_id: str
    timestamp: datetime
    signals: list[RawSignal] = Field(default_factory=list)
    sources_checked: int = 0
    total_signals_found: int = 0
    scan_duration_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
    tokens_consumed: int = 0


# --- Sentiment Agent Models ---

class SentimentDraft(BaseModel):
    """Initial sentiment analysis draft before fact-checking."""
    signal_id: str
    initial_sentiment: SentimentLevel
    confidence: float = Field(ge=0.0, le=1.0)
    key_phrases: list[str] = Field(default_factory=list)
    entities_mentioned: list[str] = Field(default_factory=list)
    reasoning: str = ""


class FactCheckResult(BaseModel):
    """Result of cross-referencing facts in sentiment analysis."""
    signal_id: str
    claims_verified: list[dict[str, Any]] = Field(default_factory=list)
    contradictions_found: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    factual_accuracy: float = Field(ge=0.0, le=1.0, default=0.5)
    needs_revision: bool = False


class SentimentAnalysis(BaseModel):
    """Final multi-step sentiment analysis result."""
    signal_id: str
    draft: SentimentDraft
    fact_check: FactCheckResult
    final_sentiment: SentimentLevel
    revised_confidence: float = Field(ge=0.0, le=1.0)
    revision_notes: str = ""
    analysis_steps: list[str] = Field(default_factory=list)
    tokens_used: int = 0


# --- Alpha Detector Models ---

class NarrativeSignal(BaseModel):
    """Detected narrative or trend in the market."""
    narrative_id: str
    name: str
    description: str
    narrative_type: NarrativeType
    tokens_involved: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_signals: list[str] = Field(default_factory=list)
    first_seen: datetime
    volume_indicator: float = 0.0
    growth_rate: float = 0.0
    social_momentum: float = 0.0


class AlphaSignal(BaseModel):
    """Actionable alpha signal detected by the system."""
    alpha_id: str
    token: str
    chain: str
    signal_type: str
    narrative: Optional[NarrativeSignal] = None
    sentiment_analysis: Optional[SentimentAnalysis] = None
    confidence: float = Field(ge=0.0, le=1.0)
    timeframe: str = "short"
    entry_price_hint: Optional[float] = None
    reasoning: str = ""
    detected_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    tokens_consumed: int = 0


# --- Risk Analyzer Models ---

class ContractRiskScore(BaseModel):
    """Smart contract risk assessment."""
    contract_address: str
    chain: str
    token_symbol: str
    overall_risk: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    checks: dict[str, Any] = Field(default_factory=dict)
    red_flags: list[str] = Field(default_factory=list)
    green_flags: list[str] = Field(default_factory=list)
    audit_status: str = "unknown"
    liquidity_locked: bool = False
    ownership_renounced: bool = False
    is_honeypot: bool = False
    is_rug_pull_risk: bool = False
    analysis_reasoning: str = ""
    tokens_used: int = 0


class RugPullIndicators(BaseModel):
    """Rug-pull detection heuristics result."""
    token_address: str
    risk_level: RiskLevel
    indicators: dict[str, float] = Field(default_factory=dict)
    warning_signs: list[str] = Field(default_factory=list)
    time_in_market: Optional[int] = None
    holder_concentration: float = 0.0
    dev_wallet_activity: str = "unknown"
    liquidity_changes_24h: float = 0.0


# --- Alert Engine Models ---

class Alert(BaseModel):
    """Priority-scored alert for users."""
    alert_id: str
    priority: AlertPriority
    title: str
    summary: str
    details: str
    alpha_signal: Optional[AlphaSignal] = None
    risk_score: Optional[ContractRiskScore] = None
    confidence: float = Field(ge=0.0, le=1.0)
    action_items: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    delivered: bool = False
    delivery_channels: list[str] = Field(default_factory=list)
    tokens_consumed: int = 0


class AlertBatch(BaseModel):
    """Batch of alerts for delivery."""
    batch_id: str
    alerts: list[Alert] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    total_tokens_consumed: int = 0


# --- Reporter Agent Models ---

class DigestReport(BaseModel):
    """Daily or weekly digest report."""
    report_id: str
    report_type: str  # daily_digest, weekly_trends, etc.
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    period_start: datetime = Field(default_factory=datetime.utcnow)
    period_end: datetime = Field(default_factory=datetime.utcnow)
    executive_summary: str = ""
    top_narratives: list[NarrativeSignal] = Field(default_factory=list)
    top_alpha_signals: list[AlphaSignal] = Field(default_factory=list)
    risk_alerts: list[ContractRiskScore] = Field(default_factory=list)
    market_overview: str = ""
    token_performance: dict[str, Any] = Field(default_factory=dict)
    agent_stats: dict[str, Any] = Field(default_factory=dict)
    total_tokens_consumed: int = 0
    content_markdown: str = ""


# --- Pipeline Models ---

class PipelineState(BaseModel):
    """State of the multi-agent pipeline."""
    pipeline_id: str
    started_at: datetime = Field(default_factory=datetime.utcnow)
    current_step: str = "idle"
    steps_completed: list[str] = Field(default_factory=list)
    scan_result: Optional[ScanResult] = None
    sentiment_results: list[SentimentAnalysis] = Field(default_factory=list)
    alpha_signals: list[AlphaSignal] = Field(default_factory=list)
    risk_scores: list[ContractRiskScore] = Field(default_factory=list)
    alerts: Optional[AlertBatch] = None
    report: Optional[DigestReport] = None
    total_tokens_consumed: int = 0
    errors: list[str] = Field(default_factory=list)
    status: str = "pending"


class AgentStats(BaseModel):
    """Statistics for a single agent."""
    agent_name: str
    cycles_completed: int = 0
    total_tokens_consumed: int = 0
    avg_tokens_per_cycle: float = 0.0
    total_errors: int = 0
    uptime_seconds: float = 0.0
    last_cycle_at: Optional[datetime] = None
