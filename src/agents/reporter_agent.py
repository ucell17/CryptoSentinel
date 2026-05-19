"""
Reporter Agent - Multi-Agent Crypto Intelligence System
========================================================
Daily digest generation and weekly trend reports.
Sixth and final agent in the pipeline - synthesizes all analysis into reports.

Token Consumption: ~15 LLM calls × 4K tokens per report = ~60K tokens/report
Daily Estimate: ~500K tokens/day (daily digest + multiple deep dives)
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
    AlphaSignal,
    ContractRiskScore,
    DigestReport,
    NarrativeSignal,
    PipelineState,
    SentimentAnalysis,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class ReporterAgent:
    """
    Reporter Agent - Comprehensive report generation for the CryptoSentinel system.
    
    Synthesizes all upstream agent outputs into clear, actionable reports:
    
    1. DAILY DIGEST: Summary of the day's most important signals, narratives, and risks
    2. WEEKLY TRENDS: Trend analysis, narrative evolution, performance tracking
    3. NARRATIVE DEEP DIVES: Detailed analysis of specific narratives
    4. RISK ASSESSMENT REPORTS: Comprehensive risk landscape overview
    
    Each report type requires multiple LLM calls for:
    - Executive summary generation
    - Data synthesis and interpretation
    - Chart/visualization descriptions
    - Actionable recommendations
    - Market outlook and predictions
    
    Reports are the final output of the multi-agent pipeline,
    converting raw intelligence into decision-ready insights.
    """
    
    AGENT_NAME = "reporter"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._reports_generated: int = 0
        self._total_tokens: int = 0
        self._report_history: list[DigestReport] = []
        self._report_types: list[str] = self.config.get("report_types", [
            "daily_digest", "weekly_trends", "narrative_deep_dive", "risk_assessment"
        ])
    
    async def generate_daily_digest(
        self,
        pipeline_state: PipelineState,
    ) -> DigestReport:
        """
        Generate a comprehensive daily digest report.
        
        Synthesizes all pipeline outputs into a single cohesive report.
        This is the most token-intensive report type.
        
        Pipeline:
        1. Executive summary generation
        2. Top narratives analysis
        3. Alpha signals review
        4. Risk landscape overview
        5. Market outlook
        6. Performance metrics
        
        Args:
            pipeline_state: Complete state from the multi-agent pipeline
            
        Returns:
            Full daily digest report
        """
        self.log.start_cycle("daily_digest")
        tokens_used = 0
        
        # Section 1: Executive Summary
        executive_summary = await self._generate_executive_summary(pipeline_state)
        tokens_used += 4000
        
        # Section 2: Narrative Analysis
        narrative_analysis = await self._analyze_narratives(pipeline_state)
        tokens_used += 4000
        
        # Section 3: Alpha Signals Review
        alpha_review = await self._review_alpha_signals(pipeline_state)
        tokens_used += 4000
        
        # Section 4: Risk Overview
        risk_overview = await self._generate_risk_overview(pipeline_state)
        tokens_used += 4000
        
        # Section 5: Market Outlook
        market_outlook = await self._generate_market_outlook(pipeline_state)
        tokens_used += 4000
        
        # Section 6: Performance & Stats
        performance = await self._generate_performance_section(pipeline_state)
        tokens_used += 3000
        
        # Section 7: Compile full report
        full_report = await self._compile_report(
            executive_summary, narrative_analysis, alpha_review,
            risk_overview, market_outlook, performance
        )
        tokens_used += 4000
        
        report = DigestReport(
            report_id=str(uuid.uuid4())[:8],
            report_type="daily_digest",
            generated_at=datetime.utcnow(),
            period_start=datetime.utcnow() - timedelta(hours=24),
            period_end=datetime.utcnow(),
            executive_summary=executive_summary,
            top_narratives=pipeline_state.alpha_signals[:5] if pipeline_state.alpha_signals else [],
            top_alpha_signals=pipeline_state.alpha_signals[:10] if pipeline_state.alpha_signals else [],
            risk_alerts=pipeline_state.risk_scores[:5] if pipeline_state.risk_scores else [],
            market_overview=market_outlook,
            agent_stats={
                "total_signals": len(pipeline_state.scan_result.signals) if pipeline_state.scan_result else 0,
                "total_analyses": len(pipeline_state.sentiment_results),
                "total_alpha": len(pipeline_state.alpha_signals),
                "total_risks": len(pipeline_state.risk_scores),
            },
            total_tokens_consumed=tokens_used,
            content_markdown=full_report,
        )
        
        self._reports_generated += 1
        self._report_history.append(report)
        self._total_tokens += tokens_used
        
        self.log.end_cycle("daily_digest", tokens_used=tokens_used)
        self.log.info(f"Daily digest generated: {tokens_used} tokens, {len(full_report)} chars")
        
        return report
    
    async def generate_weekly_trends(
        self,
        pipeline_states: list[PipelineState],
    ) -> DigestReport:
        """
        Generate weekly trend analysis report.
        
        Analyzes patterns across multiple daily cycles to identify:
        - Narrative evolution and lifecycle
        - Sentiment trend shifts
        - Emerging vs declining themes
        - Risk landscape changes
        - Performance tracking
        """
        self.log.start_cycle("weekly_trends")
        tokens_used = 0
        
        # Compile weekly data
        weekly_data = self._compile_weekly_data(pipeline_states)
        
        # Trend identification
        trends = await self._identify_trends(weekly_data)
        tokens_used += 5000
        
        # Narrative evolution
        narrative_evolution = await self._analyze_narrative_evolution(weekly_data)
        tokens_used += 5000
        
        # Performance tracking
        performance = await self._track_weekly_performance(weekly_data)
        tokens_used += 4000
        
        # Forward-looking analysis
        outlook = await self._generate_weekly_outlook(trends, narrative_evolution)
        tokens_used += 4000
        
        # Compile
        full_report = await self._compile_weekly_report(
            trends, narrative_evolution, performance, outlook
        )
        tokens_used += 4000
        
        report = DigestReport(
            report_id=str(uuid.uuid4())[:8],
            report_type="weekly_trends",
            generated_at=datetime.utcnow(),
            period_start=datetime.utcnow() - timedelta(days=7),
            period_end=datetime.utcnow(),
            executive_summary=trends.get("summary", ""),
            market_overview=outlook,
            total_tokens_consumed=tokens_used,
            content_markdown=full_report,
        )
        
        self._reports_generated += 1
        self._report_history.append(report)
        self._total_tokens += tokens_used
        
        self.log.end_cycle("weekly_trends", tokens_used=tokens_used)
        return report
    
    async def generate_narrative_deep_dive(
        self,
        narrative: NarrativeSignal,
        related_signals: list[AlphaSignal],
        related_risks: list[ContractRiskScore],
    ) -> DigestReport:
        """
        Generate a deep-dive analysis of a specific narrative.
        
        Extremely thorough analysis requiring many LLM calls.
        """
        self.log.start_cycle(f"deep_dive_{narrative.name}")
        tokens_used = 0
        
        # Historical analysis
        history = await self._analyze_narrative_history(narrative)
        tokens_used += 4000
        
        # Token analysis
        token_analysis = await self._analyze_narrative_tokens(narrative)
        tokens_used += 4000
        
        # Risk assessment
        risk_analysis = await self._analyze_narrative_risks(narrative, related_risks)
        tokens_used += 4000
        
        # Catalyst identification
        catalysts = await self._identify_catalysts(narrative)
        tokens_used += 4000
        
        # Investment thesis
        thesis = await self._generate_investment_thesis(
            narrative, history, token_analysis, risk_analysis, catalysts
        )
        tokens_used += 5000
        
        full_report = f"""# Deep Dive: {narrative.name}

## Executive Summary
{narrative.description}

## Historical Context
{history}

## Token Analysis
{token_analysis}

## Risk Assessment
{risk_analysis}

## Catalysts & Timeline
{catalysts}

## Investment Thesis
{thesis}

---
*Generated by CryptoSentinel Multi-Agent System | Tokens consumed: {tokens_used}*
"""
        
        report = DigestReport(
            report_id=str(uuid.uuid4())[:8],
            report_type="narrative_deep_dive",
            executive_summary=narrative.description,
            total_tokens_consumed=tokens_used,
            content_markdown=full_report,
        )
        
        self._reports_generated += 1
        self._report_history.append(report)
        self._total_tokens += tokens_used
        
        self.log.end_cycle(f"deep_dive_{narrative.name}", tokens_used=tokens_used)
        return report
    
    async def _generate_executive_summary(self, state: PipelineState) -> str:
        """Generate the executive summary section."""
        data_points = {
            "signals_scanned": len(state.scan_result.signals) if state.scan_result else 0,
            "sentiments_analyzed": len(state.sentiment_results),
            "alpha_signals": len(state.alpha_signals),
            "risk_assessments": len(state.risk_scores),
            "alerts_generated": len(state.alerts.alerts) if state.alerts else 0,
            "total_tokens": state.total_tokens_consumed,
        }
        
        prompt = f"""Generate an executive summary for today's crypto intelligence report:

PIPELINE METRICS:
{json.dumps(data_points, indent=2)}

TOP ALPHA SIGNALS:
{json.dumps([{"token": s.token, "confidence": s.confidence, "type": s.signal_type} for s in (state.alpha_signals[:5] or [])], indent=2)}

Write a concise executive summary covering:
1. Overall market sentiment
2. Key findings from today's analysis
3. Most important signals
4. Risk highlights
5. Action items for the reader

Keep it professional, data-driven, and actionable. 300-500 words."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a senior crypto intelligence analyst writing an executive summary. Be concise, data-driven, and actionable.",
            step_name="executive_summary",
        )
        
        return response.content
    
    async def _analyze_narratives(self, state: PipelineState) -> str:
        """Analyze top narratives for the report."""
        prompt = f"""Analyze the current crypto narrative landscape:

ALPHA SIGNALS ({len(state.alpha_signals)} total):
{json.dumps([{"token": s.token, "type": s.signal_type, "confidence": s.confidence, "reasoning": s.reasoning[:150]} for s in (state.alpha_signals[:10] or [])], indent=2)}

Provide:
1. Top 5 narratives with analysis
2. Narrative lifecycle stage for each
3. Key tokens per narrative
4. Confidence and momentum assessment
5. Cross-narrative connections

Format as structured analysis."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Analyze crypto market narratives. Identify themes, patterns, and emerging trends.",
            step_name="narrative_analysis",
        )
        
        return response.content
    
    async def _review_alpha_signals(self, state: PipelineState) -> str:
        """Review and summarize alpha signals."""
        prompt = f"""Review today's alpha signals:

SIGNALS ({len(state.alpha_signals)} detected):
{json.dumps([{"token": s.token, "chain": s.chain, "type": s.signal_type, "confidence": s.confidence, "timeframe": s.timeframe} for s in (state.alpha_signals[:15] or [])], indent=2)}

Provide:
1. Signal quality assessment
2. Top 5 highest conviction signals
3. Signal distribution by type and chain
4. Unusual patterns or anomalies
5. Recommended focus areas

Be specific and actionable."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Review crypto alpha signals. Prioritize by conviction and actionability.",
            step_name="alpha_review",
        )
        
        return response.content
    
    async def _generate_risk_overview(self, state: PipelineState) -> str:
        """Generate risk landscape overview."""
        prompt = f"""Generate risk landscape overview:

RISK ASSESSMENTS ({len(state.risk_scores)} tokens analyzed):
{json.dumps([{"token": r.token_symbol, "risk": r.overall_risk.value, "score": r.risk_score, "red_flags": len(r.red_flags)} for r in (state.risk_scores[:10] or [])], indent=2)}

ALERTS ({len(state.alerts.alerts) if state.alerts else 0} generated):
Priority distribution in pipeline state.

Provide:
1. Overall risk environment assessment
2. High-risk tokens to avoid
3. Common risk patterns detected
4. Rug-pull/malware trends
5. Safe harbor recommendations"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Assess the crypto risk landscape. Be thorough about dangers while remaining balanced.",
            step_name="risk_overview",
        )
        
        return response.content
    
    async def _generate_market_outlook(self, state: PipelineState) -> str:
        """Generate market outlook section."""
        prompt = f"""Generate crypto market outlook based on today's analysis:

SENTIMENT DATA: {len(state.sentiment_results)} signals analyzed
ALPHA SIGNALS: {len(state.alpha_signals)} detected
TOP TOKENS: {', '.join(set(s.token for s in state.alpha_signals[:10]))}

Provide:
1. Short-term outlook (24-48h)
2. Medium-term outlook (1-2 weeks)
3. Key events to watch
4. Risk factors
5. Opportunity areas

Be balanced - present both bull and bear cases."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Generate a balanced crypto market outlook. Present multiple scenarios with probabilities.",
            step_name="market_outlook",
        )
        
        return response.content
    
    async def _generate_performance_section(self, state: PipelineState) -> str:
        """Generate system performance metrics."""
        prompt = f"""Generate system performance report:

Total tokens consumed: {state.total_tokens_consumed}
Pipeline errors: {len(state.errors)}
Signals processed: {len(state.scan_result.signals) if state.scan_result else 0}

Report on:
1. System efficiency metrics
2. Token consumption breakdown
3. Signal quality metrics
4. Error analysis
5. Optimization opportunities"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Report on system performance metrics for the crypto intelligence pipeline.",
            step_name="performance_report",
        )
        
        return response.content
    
    async def _compile_report(
        self, executive, narratives, alpha, risk, outlook, performance
    ) -> str:
        """Compile all sections into a final report."""
        prompt = f"""Compile these sections into a cohesive daily report:

SECTION 1 - EXECUTIVE SUMMARY:
{executive[:500]}

SECTION 2 - NARRATIVES:
{narratives[:500]}

SECTION 3 - ALPHA SIGNALS:
{alpha[:500]}

SECTION 4 - RISK OVERVIEW:
{risk[:500]}

SECTION 5 - MARKET OUTLOOK:
{outlook[:500]}

SECTION 6 - PERFORMANCE:
{performance[:500]}

Create a well-structured markdown report. Add section transitions, key takeaways, and a conclusion."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Compile a professional daily crypto intelligence report. Make it readable and actionable.",
            step_name="report_compilation",
        )
        
        return response.content
    
    # Weekly report methods
    def _compile_weekly_data(self, states: list[PipelineState]) -> dict[str, Any]:
        """Compile data from multiple daily pipeline states."""
        all_tokens = set()
        all_signals = 0
        total_tokens_consumed = 0
        
        for state in states:
            all_signals += len(state.alpha_signals)
            total_tokens_consumed += state.total_tokens_consumed
            for signal in state.alpha_signals:
                all_tokens.add(signal.token)
        
        return {
            "days_analyzed": len(states),
            "total_signals": all_signals,
            "unique_tokens": list(all_tokens),
            "total_tokens_consumed": total_tokens_consumed,
        }
    
    async def _identify_trends(self, weekly_data: dict) -> dict:
        """Identify weekly trends."""
        response = await self.llm.generate(
            prompt=f"Identify weekly crypto trends from this data: {json.dumps(weekly_data)[:1000]}",
            step_name="weekly_trends",
        )
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"summary": response.content, "trends": []}
    
    async def _analyze_narrative_evolution(self, weekly_data: dict) -> str:
        response = await self.llm.generate(
            prompt=f"Analyze narrative evolution over the week: {json.dumps(weekly_data)[:500]}",
            step_name="narrative_evolution",
        )
        return response.content
    
    async def _track_weekly_performance(self, weekly_data: dict) -> str:
        response = await self.llm.generate(
            prompt=f"Track weekly performance metrics: {json.dumps(weekly_data)[:500]}",
            step_name="weekly_performance",
        )
        return response.content
    
    async def _generate_weekly_outlook(self, trends: dict, evolution: str) -> str:
        response = await self.llm.generate(
            prompt=f"Generate weekly outlook based on trends: {json.dumps(trends)[:500]} and evolution: {evolution[:500]}",
            step_name="weekly_outlook",
        )
        return response.content
    
    async def _compile_weekly_report(self, trends, evolution, performance, outlook) -> str:
        response = await self.llm.generate(
            prompt=f"Compile weekly report with: trends={json.dumps(trends)[:300]}, evolution={evolution[:300]}, performance={performance[:300]}, outlook={outlook[:300]}",
            step_name="weekly_report_compilation",
        )
        return response.content
    
    # Deep dive methods
    async def _analyze_narrative_history(self, narrative: NarrativeSignal) -> str:
        response = await self.llm.generate(
            prompt=f"Analyze historical context for narrative: {narrative.name} - {narrative.description}",
            step_name=f"narrative_history_{narrative.narrative_id}",
        )
        return response.content
    
    async def _analyze_narrative_tokens(self, narrative: NarrativeSignal) -> str:
        response = await self.llm.generate(
            prompt=f"Analyze tokens in narrative {narrative.name}: {', '.join(narrative.tokens_involved)}",
            step_name=f"narrative_tokens_{narrative.narrative_id}",
        )
        return response.content
    
    async def _analyze_narrative_risks(self, narrative: NarrativeSignal, risks: list[ContractRiskScore]) -> str:
        risk_summary = json.dumps([{"token": r.token_symbol, "risk": r.overall_risk.value} for r in risks[:5]])
        response = await self.llm.generate(
            prompt=f"Analyze risks for narrative {narrative.name}: {risk_summary}",
            step_name=f"narrative_risks_{narrative.narrative_id}",
        )
        return response.content
    
    async def _identify_catalysts(self, narrative: NarrativeSignal) -> str:
        response = await self.llm.generate(
            prompt=f"Identify catalysts for narrative: {narrative.name} involving {', '.join(narrative.tokens_involved)}",
            step_name=f"catalysts_{narrative.narrative_id}",
        )
        return response.content
    
    async def _generate_investment_thesis(self, narrative, history, tokens, risks, catalysts) -> str:
        response = await self.llm.generate(
            prompt=f"Generate investment thesis for {narrative.name} based on: history={history[:200]}, tokens={tokens[:200]}, risks={risks[:200]}, catalysts={catalysts[:200]}",
            step_name=f"thesis_{narrative.narrative_id}",
        )
        return response.content
    
    def get_report_history(self) -> list[DigestReport]:
        """Get all generated reports."""
        return list(self._report_history)
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "reports_generated": self._reports_generated,
            "total_tokens": self._total_tokens,
            "report_types": list(set(r.report_type for r in self._report_history)),
            "llm_calls": self.llm.call_count,
        }
