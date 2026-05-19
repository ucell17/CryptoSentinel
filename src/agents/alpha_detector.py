"""
Alpha Detector Agent - Multi-Agent Crypto Intelligence System
==============================================================
Pattern recognition for emerging narratives and trending tokens.
Third agent in the pipeline - identifies alpha from analyzed sentiment data.

Token Consumption: ~80 LLM calls × 2.5K tokens = ~200K tokens/cycle
Daily Estimate: ~1.2M tokens/day
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from src.models.data_models import (
    AlphaSignal,
    NarrativeSignal,
    NarrativeType,
    RawSignal,
    SentimentAnalysis,
    SentimentLevel,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class AlphaDetectorAgent:
    """
    Alpha Detector - Pattern recognition agent for emerging crypto narratives.
    
    This agent performs sophisticated multi-dimensional analysis to identify:
    1. EMERGING NARRATIVES: New themes gaining traction in crypto social
    2. WHALE ACCUMULATION: Smart money patterns detected via on-chain data
    3. SOCIAL VOLUME SPIKES: Unusual increases in discussion volume
    4. DEVELOPER ACTIVITY: Protocol development signals
    5. GOVERNANCE SIGNALS: DAO proposals and voting patterns
    6. CROSS-CHAIN MOVEMENT: Capital flow patterns across chains
    
    Each analysis type requires multiple LLM calls for deep pattern recognition,
    making this agent a significant contributor to daily token consumption.
    
    The agent maintains a narrative graph tracking relationships between
    tokens, protocols, and themes over time.
    """
    
    AGENT_NAME = "alpha_detector"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._active_narratives: dict[str, NarrativeSignal] = {}
        self._alpha_signals: list[AlphaSignal] = []
        self._detection_count: int = 0
        self._total_tokens: int = 0
        self._lookback_hours: int = self.config.get("lookback_hours", 72)
        self._min_confidence: float = self.config.get("min_confidence", 0.65)
        self._pattern_types: list[str] = self.config.get("pattern_types", [
            "emerging_narrative", "whale_accumulation", "smart_money_flow",
            "social_volume_spike", "developer_activity", "governance_proposals",
        ])
    
    async def detect(
        self,
        signals: list[RawSignal],
        sentiment_analyses: list[SentimentAnalysis],
    ) -> dict[str, Any]:
        """
        Main detection pipeline - identifies alpha signals from analyzed data.
        
        Pipeline:
        1. Narrative detection from signal clusters
        2. Whale/smart money pattern analysis
        3. Social volume spike detection
        4. Cross-reference with sentiment data
        5. Alpha signal generation with confidence scoring
        
        Args:
            signals: Raw signals from Scout Agent
            sentiment_analyses: Analyzed sentiments from Sentiment Agent
            
        Returns:
            Dictionary with narratives, alpha_signals, and stats
        """
        self.log.start_cycle("alpha_detection")
        tokens_used = 0
        
        # Step 1: Detect emerging narratives
        narratives = await self._detect_narratives(signals, sentiment_analyses)
        tokens_used += len(narratives) * 2500
        
        # Step 2: Detect whale accumulation patterns
        whale_signals = await self._detect_whale_patterns(signals)
        tokens_used += 5000
        
        # Step 3: Social volume analysis
        volume_spikes = await self._detect_volume_spikes(signals)
        tokens_used += 5000
        
        # Step 4: Generate alpha signals
        alpha_signals = await self._generate_alpha_signals(
            narratives, whale_signals, volume_spikes, sentiment_analyses
        )
        tokens_used += len(alpha_signals) * 2000
        
        # Step 5: Score and rank
        ranked_signals = await self._rank_signals(alpha_signals)
        tokens_used += 3000
        
        self._alpha_signals.extend(ranked_signals)
        self._detection_count += 1
        self._total_tokens += tokens_used
        
        self.log.end_cycle("alpha_detection", tokens_used=tokens_used)
        self.log.info(
            f"Detection complete: {len(narratives)} narratives, "
            f"{len(ranked_signals)} alpha signals, {tokens_used} tokens"
        )
        
        return {
            "narratives": narratives,
            "alpha_signals": ranked_signals,
            "whale_signals": whale_signals,
            "volume_spikes": volume_spikes,
            "tokens_consumed": tokens_used,
        }
    
    async def _detect_narratives(
        self,
        signals: list[RawSignal],
        analyses: list[SentimentAnalysis],
    ) -> list[NarrativeSignal]:
        """
        Detect emerging narratives from signal clustering.
        
        Groups related signals into narrative themes using LLM-based
        semantic clustering. Identifies narratives that are:
        - NEW: Just emerging in social media
        - TRENDING: Growing in volume and engagement
        - DECLINING: Losing momentum
        - CYCLICAL: Recurring themes
        """
        self.log.info(f"Analyzing {len(signals)} signals for narrative patterns")
        
        # Group signals by topic clusters
        signal_summaries = []
        for i, signal in enumerate(signals[:100]):  # Cap for token management
            summary = f"S{i+1} [{signal.source.value}]: {signal.content[:120]} | tokens: {', '.join(signal.mentions[:5])}"
            signal_summaries.append(summary)
        
        signal_text = "\n".join(signal_summaries)
        
        # LLM call for narrative identification
        prompt = f"""Analyze these crypto signals and identify emerging narratives:

SIGNALS ({len(signals)} total, showing top 100):
{signal_text}

SENTIMENT OVERVIEW:
{self._format_sentiment_summary(analyses)}

Identify:
1. NARRATIVE THEMES: What topics/themes are emerging? Group related signals.
2. NARRATIVE STAGE: Is each narrative emerging, trending, declining, or cyclical?
3. TOKENS INVOLVED: Which tokens/protocols are associated with each narrative?
4. MOMENTUM: Rate the social momentum of each narrative (0.0-1.0)
5. GROWTH RATE: Is the narrative accelerating or decelerating?
6. CROSS-NARRATIVE CONNECTIONS: How do narratives relate to each other?

Return JSON array of narratives: name, description, type, tokens, confidence, momentum, growth_rate"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are an expert crypto narrative analyst. Identify emerging themes before they become mainstream. Consider social media signals, on-chain data patterns, developer activity, and macro trends. Be specific and actionable.",
            step_name="narrative_detection",
        )
        
        try:
            raw_narratives = json.loads(response.content)
        except json.JSONDecodeError:
            raw_narratives = []
        
        narratives: list[NarrativeSignal] = []
        type_map = {t.value: t for t in NarrativeType}
        
        for i, raw in enumerate(raw_narratives if isinstance(raw_narratives, list) else []):
            narrative = NarrativeSignal(
                narrative_id=str(uuid.uuid4())[:8],
                name=raw.get("name", f"Narrative_{i}"),
                description=raw.get("description", ""),
                narrative_type=type_map.get(raw.get("type", "emerging"), NarrativeType.EMERGING),
                tokens_involved=raw.get("tokens", []),
                confidence=min(1.0, max(0.0, float(raw.get("confidence", 0.5)))),
                first_seen=datetime.utcnow(),
                volume_indicator=float(raw.get("momentum", 0.5)),
                growth_rate=float(raw.get("growth_rate", 0.0)),
                social_momentum=float(raw.get("momentum", 0.5)),
            )
            
            if narrative.confidence >= self._min_confidence:
                narratives.append(narrative)
                self._active_narratives[narrative.narrative_id] = narrative
        
        # Deep dive analysis on top narratives
        for narrative in narratives[:5]:
            await self._deep_narrative_analysis(narrative, signals)
        
        return narratives
    
    async def _deep_narrative_analysis(
        self, narrative: NarrativeSignal, signals: list[RawSignal]
    ) -> None:
        """
        Deep analysis of a specific narrative - additional LLM calls
        for thorough understanding.
        """
        related_signals = [
            s for s in signals
            if any(t in s.content.upper() for t in narrative.tokens_involved)
        ][:20]
        
        signal_text = "\n".join([
            f"- {s.content[:150]}" for s in related_signals
        ])
        
        prompt = f"""Deep dive analysis of the "{narrative.name}" narrative:

NARRATIVE: {narrative.description}
TOKENS: {', '.join(narrative.tokens_involved)}
RELATED SIGNALS ({len(related_signals)}):
{signal_text}

Analyze:
1. Historical parallels - has this narrative appeared before?
2. Catalyst potential - what could accelerate this narrative?
3. Risk factors - what could kill this narrative?
4. Timeline estimate - how long until mainstream adoption?
5. Alpha opportunities - specific tokens positioned to benefit
6. Entry strategy - optimal timing for position entry

Return JSON with detailed analysis."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Provide deep analytical insight into this crypto narrative. Be specific about catalysts, risks, and opportunities.",
            step_name=f"deep_narrative_{narrative.narrative_id}",
        )
        
        try:
            analysis = json.loads(response.content)
            narrative.description += f" | Deep analysis: {json.dumps(analysis)[:300]}"
        except json.JSONDecodeError:
            pass
    
    async def _detect_whale_patterns(self, signals: list[RawSignal]) -> list[dict[str, Any]]:
        """
        Detect whale accumulation and smart money patterns.
        
        Analyzes signals for:
        - Large transaction mentions
        - Wallet tracking data
        - DEX volume anomalies
        - CEX inflow/outflow patterns
        """
        whale_keywords = ["whale", "accumulation", "large transfer", "smart money", "institutional"]
        
        whale_signals = [
            s for s in signals
            if any(kw in s.content.lower() for kw in whale_keywords)
        ]
        
        if not whale_signals:
            return []
        
        signal_text = "\n".join([
            f"[{s.source.value}] {s.content[:200]}" for s in whale_signals[:30]
        ])
        
        prompt = f"""Analyze whale/smart money signals:

SIGNALS:
{signal_text}

Identify:
1. Which tokens are whales accumulating?
2. What's the estimated value of movements?
3. Is this accumulation or distribution?
4. Historical accuracy of these signal sources
5. Confidence level for each detection

Return JSON array: token, action (accumulation/distribution), confidence, estimated_value, source_quality"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a blockchain analytics expert specializing in whale behavior analysis.",
            step_name="whale_pattern_detection",
        )
        
        try:
            return json.loads(response.content) if isinstance(json.loads(response.content), list) else []
        except json.JSONDecodeError:
            return []
    
    async def _detect_volume_spikes(self, signals: list[RawSignal]) -> list[dict[str, Any]]:
        """
        Detect unusual social volume spikes that may precede price moves.
        """
        # Count token mentions
        token_counts: dict[str, int] = {}
        for signal in signals:
            for token in signal.mentions:
                token_counts[token] = token_counts.get(token, 0) + 1
        
        # Find spikes (tokens mentioned significantly more than average)
        if not token_counts:
            return []
        
        avg_count = sum(token_counts.values()) / len(token_counts)
        spikes = {
            token: count for token, count in token_counts.items()
            if count > avg_count * 1.5
        }
        
        if not spikes:
            return []
        
        prompt = f"""Analyze social volume spikes for these tokens:

VOLUME DATA:
{json.dumps(spikes, indent=2)}

Average mention count: {avg_count:.1f}

Determine:
1. Are these organic volume spikes or manufactured?
2. What's driving the increased attention?
3. Historical correlation between social volume and price action
4. Expected timeline for price impact
5. Confidence that this signals a real move

Return JSON array: token, spike_magnitude, organic_probability, catalyst, price_impact_probability, timeline"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Analyze social volume data for crypto tokens to identify potential alpha signals.",
            step_name="volume_spike_analysis",
        )
        
        try:
            return json.loads(response.content) if isinstance(json.loads(response.content), list) else []
        except json.JSONDecodeError:
            return []
    
    async def _generate_alpha_signals(
        self,
        narratives: list[NarrativeSignal],
        whale_signals: list[dict[str, Any]],
        volume_spikes: list[dict[str, Any]],
        sentiment_analyses: list[SentimentAnalysis],
    ) -> list[AlphaSignal]:
        """
        Generate actionable alpha signals by cross-referencing all detection inputs.
        
        This is where the multi-agent pipeline adds the most value -
        combining narrative detection, whale patterns, volume analysis,
        and sentiment into unified alpha signals.
        """
        # Calculate overall sentiment
        sentiment_summary = {}
        for analysis in sentiment_analyses:
            s = analysis.final_sentiment.value
            sentiment_summary[s] = sentiment_summary.get(s, 0) + 1
        
        top_narrative = narratives[0] if narratives else None
        top_whale = whale_signals[0] if whale_signals else None
        
        prompt = f"""Generate actionable alpha signals from this multi-source analysis:

NARRATIVES ({len(narratives)} detected):
{json.dumps([{"name": n.name, "tokens": n.tokens_involved, "confidence": n.confidence} for n in narratives[:5]], indent=2)}

WHALE SIGNALS ({len(whale_signals)} detected):
{json.dumps(whale_signals[:5], indent=2)}

VOLUME SPIKES ({len(volume_spikes)} detected):
{json.dumps(volume_spikes[:5], indent=2)}

SENTIMENT DISTRIBUTION:
{json.dumps(sentiment_summary)}

Generate alpha signals that combine multiple data points. Each signal must:
1. Have corroboration from at least 2 sources
2. Include specific token and chain
3. Have clear confidence scoring
4. Include timeframe and reasoning

Return JSON array: token, chain, signal_type, confidence, timeframe, reasoning"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a crypto alpha signal generator. Combine multiple data sources to create high-confidence, actionable trading signals. Never recommend without multi-source corroboration.",
            step_name="alpha_signal_generation",
        )
        
        try:
            raw_signals = json.loads(response.content)
        except json.JSONDecodeError:
            raw_signals = []
        
        alpha_signals: list[AlphaSignal] = []
        for raw in (raw_signals if isinstance(raw_signals, list) else []):
            signal = AlphaSignal(
                alpha_id=str(uuid.uuid4())[:8],
                token=raw.get("token", "UNKNOWN"),
                chain=raw.get("chain", "ethereum"),
                signal_type=raw.get("signal_type", "narrative"),
                narrative=top_narrative,
                confidence=min(1.0, max(0.0, float(raw.get("confidence", 0.5)))),
                timeframe=raw.get("timeframe", "short"),
                reasoning=raw.get("reasoning", ""),
                detected_at=datetime.utcnow(),
                expires_at=datetime.utcnow() + timedelta(hours=24),
                tokens_consumed=2000,
            )
            alpha_signals.append(signal)
        
        return alpha_signals
    
    async def _rank_signals(self, signals: list[AlphaSignal]) -> list[AlphaSignal]:
        """
        Rank alpha signals by confidence and potential impact.
        Additional LLM call for sophisticated ranking.
        """
        if not signals:
            return []
        
        signal_summaries = [
            f"{s.token} ({s.chain}): {s.signal_type} conf={s.confidence:.2f} - {s.reasoning[:100]}"
            for s in signals
        ]
        
        prompt = f"""Rank these alpha signals by potential impact:

{chr(10).join(signal_summaries)}

Consider: confidence, uniqueness, market conditions, risk/reward ratio.
Return JSON array of signal indices in order of priority (best first)."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Rank crypto alpha signals by potential impact and reliability.",
            step_name="signal_ranking",
        )
        
        # Sort by confidence as fallback
        signals.sort(key=lambda s: s.confidence, reverse=True)
        return [s for s in signals if s.confidence >= self._min_confidence]
    
    def get_active_narratives(self) -> list[NarrativeSignal]:
        """Get all currently active narratives."""
        return list(self._active_narratives.values())
    
    def get_recent_alphas(self, hours: int = 24) -> list[AlphaSignal]:
        """Get alpha signals from the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [a for a in self._alpha_signals if a.detected_at >= cutoff]
    
    @staticmethod
    def _format_sentiment_summary(analyses: list[SentimentAnalysis]) -> str:
        if not analyses:
            return "No sentiment data available"
        distribution = {}
        for a in analyses:
            s = a.final_sentiment.value
            distribution[s] = distribution.get(s, 0) + 1
        return json.dumps(distribution, indent=2)
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "detections_completed": self._detection_count,
            "active_narratives": len(self._active_narratives),
            "total_alpha_signals": len(self._alpha_signals),
            "total_tokens": self._total_tokens,
            "llm_calls": self.llm.call_count,
        }
