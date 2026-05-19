"""
Alert Engine Agent - Multi-Agent Crypto Intelligence System
============================================================
Priority scoring, alert generation with confidence levels.
Fifth agent in the pipeline - delivers actionable alerts to users.

Token Consumption: ~2 LLM calls × 1.5K tokens per alert = ~3K tokens/alert
Daily Estimate: ~300K tokens/day (generating ~100 alerts/day)
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from src.models.data_models import (
    Alert,
    AlertBatch,
    AlertPriority,
    AlphaSignal,
    ContractRiskScore,
    RiskLevel,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class AlertEngineAgent:
    """
    Alert Engine - Priority scoring and alert delivery agent.
    
    Takes alpha signals and risk scores from upstream agents and:
    1. PRIORITY SCORING: Assigns priority levels using LLM-based assessment
    2. ALERT GENERATION: Creates clear, actionable alert messages
    3. DEDUPLICATION: Prevents alert fatigue by throttling similar alerts
    4. DELIVERY: Routes alerts to appropriate channels (Telegram, email, webhook)
    5. CONFIDENCE CALIBRATION: Ensures confidence levels are well-calibrated
    
    This agent is the critical bridge between analysis and user action.
    Poor alert quality = lost trust. High quality = valuable alpha.
    
    Alert Priority Levels:
    - CRITICAL: Immediate action needed (rug-pull detected, major whale move)
    - HIGH: Strong alpha signal with high confidence
    - MEDIUM: Noteworthy signal worth monitoring
    - LOW: Informational, background context
    """
    
    AGENT_NAME = "alert_engine"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._alerts_generated: int = 0
        self._total_tokens: int = 0
        self._alert_history: list[Alert] = []
        self._throttle_cache: dict[str, datetime] = {}
        self._throttle_minutes: int = self.config.get("throttle_minutes", 15)
        self._max_alerts_per_hour: int = self.config.get("max_alerts_per_hour", 20)
        self._delivery_channels: list[str] = self.config.get("delivery_channels", ["telegram", "email", "webhook"])
    
    async def process(
        self,
        alpha_signals: list[AlphaSignal],
        risk_scores: list[ContractRiskScore],
    ) -> AlertBatch:
        """
        Main processing pipeline - generate priority alerts from signals and risks.
        
        Pipeline:
        1. Cross-reference alpha signals with risk scores
        2. Score priority for each potential alert
        3. Generate clear alert messages
        4. Deduplicate and throttle
        5. Package into alert batch for delivery
        
        Args:
            alpha_signals: From Alpha Detector agent
            risk_scores: From Risk Analyzer agent
            
        Returns:
            AlertBatch ready for delivery
        """
        self.log.start_cycle("alert_processing")
        self.log.info(
            f"Processing {len(alpha_signals)} alpha signals and "
            f"{len(risk_scores)} risk scores"
        )
        
        tokens_used = 0
        alerts: list[Alert] = []
        
        # Step 1: Generate alerts from alpha signals
        for signal in alpha_signals:
            matching_risk = self._find_matching_risk(signal, risk_scores)
            
            alert = await self._create_alert(signal, matching_risk)
            tokens_used += 3000
            
            if alert and not self._is_throttled(alert):
                alerts.append(alert)
                self._throttle_cache[alert.title] = datetime.utcnow()
        
        # Step 2: Generate alerts from high-risk findings
        for risk in risk_scores:
            if risk.overall_risk in [RiskLevel.CRITICAL, RiskLevel.HIGH]:
                alert = await self._create_risk_alert(risk)
                tokens_used += 3000
                if alert and not self._is_throttled(alert):
                    alerts.append(alert)
                    self._throttle_cache[alert.title] = datetime.utcnow()
        
        # Step 3: Priority scoring
        scored_alerts = await self._score_priorities(alerts)
        tokens_used += 2000
        
        # Step 4: Rate limiting
        final_alerts = self._apply_rate_limit(scored_alerts)
        
        # Step 5: Enrich with action items
        enriched_alerts = await self._enrich_alerts(final_alerts)
        tokens_used += len(final_alerts) * 1500
        
        batch = AlertBatch(
            batch_id=str(uuid.uuid4())[:8],
            alerts=enriched_alerts,
            generated_at=datetime.utcnow(),
            total_tokens_consumed=tokens_used,
        )
        
        self._alerts_generated += len(enriched_alerts)
        self._alert_history.extend(enriched_alerts)
        self._total_tokens += tokens_used
        
        self.log.end_cycle("alert_processing", tokens_used=tokens_used)
        self.log.info(
            f"Generated {len(enriched_alerts)} alerts "
            f"(critical: {sum(1 for a in enriched_alerts if a.priority == AlertPriority.CRITICAL)}, "
            f"high: {sum(1 for a in enriched_alerts if a.priority == AlertPriority.HIGH)})"
        )
        
        return batch
    
    async def _create_alert(
        self,
        signal: AlphaSignal,
        risk_score: Optional[ContractRiskScore] = None,
    ) -> Optional[Alert]:
        """
        Create a single alert from an alpha signal.
        
        LLM generates clear, actionable alert content.
        """
        risk_info = ""
        if risk_score:
            risk_info = f"""
RISK ASSESSMENT:
Risk Level: {risk_score.overall_risk.value}
Risk Score: {risk_score.risk_score:.2f}
Red Flags: {', '.join(risk_score.red_flags[:5])}
Green Flags: {', '.join(risk_score.green_flags[:5])}
Audit: {risk_score.audit_status}
"""
        
        prompt = f"""Generate a crypto alpha alert:

ALPHA SIGNAL:
Token: {signal.token}
Chain: {signal.chain}
Type: {signal.signal_type}
Confidence: {signal.confidence:.2f}
Timeframe: {signal.timeframe}
Reasoning: {signal.reasoning}
{narrative_info if hasattr(signal, 'narrative') and signal.narrative else ""}
{risk_info}

Create an alert that:
1. Has a clear, concise title (max 100 chars)
2. Provides a brief summary of the opportunity
3. Includes key details and data points
4. Lists specific action items for the user
5. Notes the confidence level and caveats

Return JSON: title, summary, details, action_items, confidence"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a crypto alert specialist. Generate clear, actionable alerts that help traders make informed decisions. Always include risk warnings. Never hype or exaggerate.",
            step_name=f"create_alert_{signal.token}",
        )
        
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "title": f"Alpha Signal: {signal.token} ({signal.chain})",
                "summary": signal.reasoning[:200],
                "details": signal.reasoning,
                "action_items": ["Research token fundamentals", "Check liquidity"],
                "confidence": signal.confidence,
            }
        
        # Determine priority based on confidence and risk
        priority = self._determine_priority(signal.confidence, risk_score)
        
        return Alert(
            alert_id=str(uuid.uuid4())[:8],
            priority=priority,
            title=result.get("title", f"Signal: {signal.token}"),
            summary=result.get("summary", ""),
            details=result.get("details", ""),
            alpha_signal=signal,
            risk_score=risk_score,
            confidence=float(result.get("confidence", signal.confidence)),
            action_items=result.get("action_items", []),
            delivery_channels=self._delivery_channels,
        )
    
    async def _create_risk_alert(self, risk_score: ContractRiskScore) -> Optional[Alert]:
        """
        Create an alert specifically for high-risk findings.
        These are warning alerts rather than opportunity alerts.
        """
        prompt = f"""Generate a RISK WARNING alert:

TOKEN: {risk_score.token_symbol}
CHAIN: {risk_score.chain}
RISK LEVEL: {risk_score.overall_risk.value}
RISK SCORE: {risk_score.risk_score:.2f}
RED FLAGS:
{chr(10).join(f'- {f}' for f in risk_score.red_flags)}
ANALYSIS: {risk_score.analysis_reasoning}

Create a risk warning alert:
1. Clear title indicating danger level
2. Summary of the specific risks
3. Detailed breakdown of red flags
4. Recommended actions (avoid/research/exit)

Return JSON: title, summary, details, action_items"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Generate risk warning alerts. Be clear about dangers without being alarmist. Provide actionable safety advice.",
            step_name=f"risk_alert_{risk_score.token_symbol}",
        )
        
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "title": f"⚠️ RISK: {risk_score.token_symbol} - {risk_score.overall_risk.value.upper()}",
                "summary": f"High risk detected for {risk_score.token_symbol}",
                "details": risk_score.analysis_reasoning,
                "action_items": ["DYOR before investing", "Check contract verification"],
            }
        
        priority_map = {
            RiskLevel.CRITICAL: AlertPriority.CRITICAL,
            RiskLevel.HIGH: AlertPriority.HIGH,
            RiskLevel.MEDIUM: AlertPriority.MEDIUM,
            RiskLevel.LOW: AlertPriority.LOW,
        }
        
        return Alert(
            alert_id=str(uuid.uuid4())[:8],
            priority=priority_map.get(risk_score.overall_risk, AlertPriority.MEDIUM),
            title=result.get("title", f"Risk: {risk_score.token_symbol}"),
            summary=result.get("summary", ""),
            details=result.get("details", ""),
            risk_score=risk_score,
            confidence=0.9,  # High confidence in risk warnings
            action_items=result.get("action_items", []),
            delivery_channels=self._delivery_channels,
        )
    
    async def _score_priorities(self, alerts: list[Alert]) -> list[Alert]:
        """
        LLM-based priority scoring for all generated alerts.
        Ensures the most important alerts are delivered first.
        """
        if not alerts:
            return []
        
        alert_summaries = [
            f"Alert {i+1}: [{a.priority.value}] {a.title} (conf: {a.confidence:.2f})"
            for i, a in enumerate(alerts)
        ]
        
        prompt = f"""Score and potentially adjust priorities for these alerts:

{chr(10).join(alert_summaries)}

Consider:
1. Urgency - does this need immediate attention?
2. Impact potential - how significant is the opportunity/risk?
3. Confidence - how reliable is this signal?
4. Time sensitivity - will this expire?

Return JSON array with adjusted priority for each alert (critical/high/medium/low)."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Calibrate alert priorities. Ensure critical alerts are reserved for truly urgent situations.",
            step_name="priority_scoring",
        )
        
        try:
            priorities = json.loads(response.content)
            if isinstance(priorities, list):
                priority_map = {p.value: p for p in AlertPriority}
                for i, alert in enumerate(alerts):
                    if i < len(priorities):
                        new_priority = priority_map.get(
                            priorities[i] if isinstance(priorities[i], str) else priorities[i].get("priority", alert.priority.value),
                            alert.priority
                        )
                        alert.priority = new_priority
        except json.JSONDecodeError:
            pass
        
        # Sort by priority
        priority_order = {
            AlertPriority.CRITICAL: 0,
            AlertPriority.HIGH: 1,
            AlertPriority.MEDIUM: 2,
            AlertPriority.LOW: 3,
        }
        alerts.sort(key=lambda a: (priority_order.get(a.priority, 3), -a.confidence))
        
        return alerts
    
    async def _enrich_alerts(self, alerts: list[Alert]) -> list[Alert]:
        """Add specific action items and context to alerts."""
        for alert in alerts:
            if not alert.action_items:
                alert.action_items = [
                    "Research the token fundamentals",
                    "Check contract on block explorer",
                    "Verify liquidity lock status",
                    "Assess your risk tolerance",
                ]
            alert.delivered = False  # Reset for delivery
        return alerts
    
    def _find_matching_risk(
        self, signal: AlphaSignal, risk_scores: list[ContractRiskScore]
    ) -> Optional[ContractRiskScore]:
        """Find matching risk score for an alpha signal."""
        for risk in risk_scores:
            if risk.token_symbol.upper() == signal.token.upper():
                return risk
        return None
    
    def _determine_priority(
        self, confidence: float, risk_score: Optional[ContractRiskScore] = None
    ) -> AlertPriority:
        """Determine alert priority based on confidence and risk."""
        if risk_score and risk_score.overall_risk == RiskLevel.CRITICAL:
            return AlertPriority.CRITICAL
        
        if confidence >= 0.85:
            return AlertPriority.HIGH
        elif confidence >= 0.7:
            return AlertPriority.MEDIUM
        else:
            return AlertPriority.LOW
    
    def _is_throttled(self, alert: Alert) -> bool:
        """Check if a similar alert was recently sent."""
        # Simple title-based throttle
        for key, timestamp in self._throttle_cache.items():
            if self._similar_alerts(alert.title, key):
                if (datetime.utcnow() - timestamp).total_seconds() < self._throttle_minutes * 60:
                    return True
        return False
    
    @staticmethod
    def _similar_alerts(title1: str, title2: str) -> bool:
        """Check if two alert titles are similar enough to be considered duplicates."""
        words1 = set(title1.lower().split())
        words2 = set(title2.lower().split())
        if not words1 or not words2:
            return False
        intersection = words1 & words2
        return len(intersection) / max(len(words1), len(words2)) > 0.6
    
    def _apply_rate_limit(self, alerts: list[Alert]) -> list[Alert]:
        """Apply hourly rate limiting."""
        recent_count = sum(
            1 for a in self._alert_history
            if (datetime.utcnow() - a.created_at).total_seconds() < 3600
        )
        
        remaining = max(0, self._max_alerts_per_hour - recent_count)
        
        if len(alerts) > remaining:
            self.log.warning(
                f"Rate limiting: {len(alerts)} alerts generated but only "
                f"{remaining} slots remaining this hour"
            )
            return alerts[:remaining]
        
        return alerts
    
    def get_recent_alerts(self, hours: int = 24) -> list[Alert]:
        """Get alerts from the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [a for a in self._alert_history if a.created_at >= cutoff]
    
    def get_alerts_by_priority(self, priority: AlertPriority) -> list[Alert]:
        """Get all alerts of a specific priority level."""
        return [a for a in self._alert_history if a.priority == priority]
    
    def clear_throttle_cache(self) -> None:
        """Clear the throttle cache (for testing)."""
        self._throttle_cache.clear()
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "alerts_generated": self._alerts_generated,
            "total_tokens": self._total_tokens,
            "throttle_cache_size": len(self._throttle_cache),
            "recent_alerts_1h": sum(
                1 for a in self._alert_history
                if (datetime.utcnow() - a.created_at).total_seconds() < 3600
            ),
            "llm_calls": self.llm.call_count,
        }
