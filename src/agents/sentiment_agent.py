"""
Sentiment Agent - Multi-Agent Crypto Intelligence System
=========================================================
Multi-step sentiment analysis pipeline: draft → fact-check → revise.
Second agent in the pipeline - processes signals from the Scout Agent.

Token Consumption: ~3 LLM calls per signal × 3K tokens = ~9K tokens/signal
Daily Estimate: ~1.5M tokens/day (processing ~170 signals/day)
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from src.models.data_models import (
    RawSignal,
    SentimentAnalysis,
    SentimentDraft,
    SentimentLevel,
    FactCheckResult,
    ScanResult,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class SentimentAgent:
    """
    Sentiment Agent - Multi-step sentiment analysis for crypto signals.
    
    Unlike simple sentiment classifiers, this agent uses a rigorous 3-step
    pipeline that mirrors how expert analysts work:
    
    Step 1: DRAFT - Initial sentiment assessment with reasoning
    Step 2: FACT-CHECK - Cross-reference claims against known data
    Step 3: REVISE - Refine sentiment based on fact-check findings
    
    This multi-step approach consumes 3x more tokens than single-pass
    analysis but produces significantly higher quality results.
    
    Additional capabilities:
    - Multi-language sentiment analysis (EN, CN, KR, JP)
    - Sarcasm and irony detection
    - Bot/influence campaign detection
    - Sentiment aggregation across sources
    """
    
    AGENT_NAME = "sentiment"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._analyses_completed: int = 0
        self._total_tokens: int = 0
        self._sentiment_distribution: dict[str, int] = {
            level.value: 0 for level in SentimentLevel
        }
        self._batch_size: int = self.config.get("batch_size", 25)
        self._supported_languages = self.config.get("languages", ["en", "zh", "ko", "ja"])
    
    async def analyze_batch(self, signals: list[RawSignal]) -> list[SentimentAnalysis]:
        """
        Analyze a batch of signals through the multi-step sentiment pipeline.
        
        Each signal goes through:
        1. Draft sentiment assessment
        2. Fact-checking and verification
        3. Sentiment revision based on new information
        
        This is a MAJOR token consumption operation - 3 LLM calls per signal.
        
        Args:
            signals: List of raw signals from the Scout Agent
            
        Returns:
            List of completed sentiment analyses
        """
        self.log.info(f"Starting batch sentiment analysis of {len(signals)} signals")
        self.log.start_cycle(f"batch_analysis_{len(signals)}")
        
        analyses: list[SentimentAnalysis] = []
        
        # Process in batches to manage rate limits
        for i in range(0, len(signals), self._batch_size):
            batch = signals[i:i + self._batch_size]
            batch_analyses = await self._process_batch(batch)
            analyses.extend(batch_analyses)
        
        # Aggregate sentiment trends
        await self._aggregate_sentiments(analyses)
        
        self._analyses_completed += len(analyses)
        self.log.end_cycle(f"batch_analysis", tokens_used=sum(a.tokens_used for a in analyses))
        
        return analyses
    
    async def _process_batch(self, signals: list[RawSignal]) -> list[SentimentAnalysis]:
        """Process a batch of signals through the full pipeline."""
        analyses: list[SentimentAnalysis] = []
        
        for signal in signals:
            try:
                analysis = await self.analyze_single(signal)
                analyses.append(analysis)
            except Exception as e:
                self.log.error(f"Error analyzing signal {signal.id}: {e}")
        
        return analyses
    
    async def analyze_single(self, signal: RawSignal) -> SentimentAnalysis:
        """
        Full multi-step sentiment analysis of a single signal.
        
        Pipeline:
        Step 1 (DRAFT): Initial sentiment with confidence and reasoning
        Step 2 (FACT-CHECK): Verify claims and check for contradictions
        Step 3 (REVISE): Refine sentiment based on fact-check results
        
        Each step feeds into the next, creating a chain of LLM calls
        that progressively refines the analysis.
        """
        tokens_used = 0
        
        # === STEP 1: DRAFT ===
        draft = await self._step_draft(signal)
        tokens_used += 3000
        
        # === STEP 2: FACT-CHECK ===
        fact_check = await self._step_factcheck(signal, draft)
        tokens_used += 3000
        
        # === STEP 3: REVISE ===
        revision = await self._step_revise(signal, draft, fact_check)
        tokens_used += 3000
        
        # Build final analysis
        analysis = SentimentAnalysis(
            signal_id=signal.id,
            draft=draft,
            fact_check=fact_check,
            final_sentiment=revision.get("sentiment", draft.initial_sentiment),
            revised_confidence=revision.get("confidence", draft.confidence),
            revision_notes=revision.get("notes", ""),
            analysis_steps=["draft", "fact_check", "revise"],
            tokens_used=tokens_used,
        )
        
        # Track distribution
        self._sentiment_distribution[analysis.final_sentiment.value] += 1
        self._total_tokens += tokens_used
        
        self.log.info(
            f"Signal {signal.id}: {analysis.final_sentiment.value} "
            f"(confidence: {analysis.revised_confidence:.2f}, tokens: {tokens_used})"
        )
        
        return analysis
    
    async def _step_draft(self, signal: RawSignal) -> SentimentDraft:
        """
        Step 1: Draft sentiment analysis.
        
        Initial assessment of sentiment with key phrase extraction,
        entity identification, and preliminary confidence score.
        
        LLM Call #1 per signal - substantial token consumption.
        """
        prompt = f"""Perform an initial sentiment analysis on this crypto signal:

SOURCE: {signal.source.value}
AUTHOR: {signal.author}
CONTENT: {signal.content}
MENTIONED TOKENS: {', '.join(signal.mentions) if signal.mentions else 'None detected'}
ENGAGEMENT SCORE: {signal.engagement_score}
TIMESTAMP: {signal.timestamp.isoformat()}

Analyze and provide:
1. Initial sentiment classification (very_bullish/bullish/neutral/bearish/very_bearish)
2. Confidence level (0.0-1.0)
3. Key phrases that indicate sentiment
4. Entities mentioned (tokens, protocols, people, exchanges)
5. Detailed reasoning for the sentiment assessment
6. Potential biases or manipulation signals

Consider: market context, source credibility, language patterns, 
emoji usage, specific claims vs vague statements, pump-and-dump indicators.

Return structured JSON with: sentiment, confidence, key_phrases, entities, reasoning"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are an expert crypto sentiment analyst. Provide nuanced, evidence-based sentiment assessments. Consider market psychology, social dynamics, and manipulation patterns common in crypto markets.",
            step_name=f"draft_{signal.id}",
        )
        
        # Parse response
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "sentiment": "neutral",
                "confidence": 0.5,
                "key_phrases": [],
                "entities": signal.mentions,
                "reasoning": response.content[:500],
            }
        
        sentiment_map = {s.value: s for s in SentimentLevel}
        
        return SentimentDraft(
            signal_id=signal.id,
            initial_sentiment=sentiment_map.get(result.get("sentiment", "neutral"), SentimentLevel.NEUTRAL),
            confidence=min(1.0, max(0.0, float(result.get("confidence", 0.5)))),
            key_phrases=result.get("key_phrases", []),
            entities_mentioned=result.get("entities", signal.mentions),
            reasoning=result.get("reasoning", ""),
        )
    
    async def _step_factcheck(self, signal: RawSignal, draft: SentimentDraft) -> FactCheckResult:
        """
        Step 2: Fact-checking and verification.
        
        Cross-references claims made in the signal against known information.
        Checks for contradictions, verifies specific claims, and assesses
        factual accuracy.
        
        LLM Call #2 per signal - critical for reducing false positives.
        """
        prompt = f"""Fact-check this crypto signal analysis:

ORIGINAL SIGNAL:
Source: {signal.source.value} | Author: {signal.author}
Content: {signal.content}

INITIAL ANALYSIS:
Sentiment: {draft.initial_sentiment.value} (confidence: {draft.confidence})
Key phrases: {', '.join(draft.key_phrases)}
Entities: {', '.join(draft.entities_mentioned)}
Reasoning: {draft.reasoning}

Verify the following:
1. Are the specific claims in the signal factual? (e.g., price movements, partnerships, announcements)
2. Are there contradictions between claims and known facts?
3. Is the source potentially biased or incentivized?
4. Is the sentiment assessment proportional to the evidence?
5. Are there signs of coordinated inauthentic behavior?
6. What supporting evidence exists for the claims?

Return JSON with:
- claims_verified: list of {{claim, verified: true/false, evidence}}
- contradictions_found: list of contradiction descriptions
- supporting_evidence: list of supporting facts
- factual_accuracy: 0.0-1.0
- needs_revision: true/false"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a crypto fact-checker. Verify claims rigorously. Check for common misinformation patterns: fake partnerships, exaggerated metrics, manipulated screenshots, wash trading signals. Be skeptical but fair.",
            step_name=f"factcheck_{signal.id}",
        )
        
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "claims_verified": [],
                "contradictions_found": [],
                "supporting_evidence": [],
                "factual_accuracy": 0.5,
                "needs_revision": False,
            }
        
        return FactCheckResult(
            signal_id=signal.id,
            claims_verified=result.get("claims_verified", []),
            contradictions_found=result.get("contradictions_found", []),
            supporting_evidence=result.get("supporting_evidence", []),
            factual_accuracy=min(1.0, max(0.0, float(result.get("factual_accuracy", 0.5)))),
            needs_revision=result.get("needs_revision", False),
        )
    
    async def _step_revise(
        self, signal: RawSignal, draft: SentimentDraft, fact_check: FactCheckResult
    ) -> dict[str, Any]:
        """
        Step 3: Sentiment revision based on fact-check results.
        
        Refines the initial sentiment assessment using the fact-check
        findings. May confirm, adjust, or reverse the initial assessment.
        
        LLM Call #3 per signal - final refinement step.
        """
        revision_needed = fact_check.needs_revision or fact_check.factual_accuracy < 0.6
        
        prompt = f"""Revise this sentiment analysis based on fact-check results:

INITIAL ASSESSMENT:
Sentiment: {draft.initial_sentiment.value}
Confidence: {draft.confidence}
Reasoning: {draft.reasoning}

FACT-CHECK RESULTS:
Factual Accuracy: {fact_check.factual_accuracy}
Contradictions: {fact_check.contradictions_found}
Supporting Evidence: {fact_check.supporting_evidence}
Claims Verified: {json.dumps(fact_check.claims_verified[:3])}
Needs Revision: {revision_needed}

Based on the fact-check, provide revised sentiment:
1. Updated sentiment classification (very_bullish/bullish/neutral/bearish/very_bearish)
2. Updated confidence (0.0-1.0) - should decrease if fact-check found issues
3. Notes on what changed and why
4. Final assessment summary

Return JSON: sentiment, confidence, notes, summary"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a senior crypto analyst performing final sentiment revision. Integrate fact-check findings to produce the most accurate sentiment assessment possible. Adjust confidence based on evidence quality.",
            step_name=f"revise_{signal.id}",
        )
        
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "sentiment": draft.initial_sentiment.value,
                "confidence": draft.confidence * 0.8,
                "notes": "Unable to parse revision, using draft with reduced confidence",
                "summary": "",
            }
        
        sentiment_map = {s.value: s for s in SentimentLevel}
        
        return {
            "sentiment": sentiment_map.get(result.get("sentiment", "neutral"), SentimentLevel.NEUTRAL),
            "confidence": min(1.0, max(0.0, float(result.get("confidence", 0.5)))),
            "notes": result.get("notes", ""),
            "summary": result.get("summary", ""),
        }
    
    async def _aggregate_sentiments(self, analyses: list[SentimentAnalysis]) -> dict[str, Any]:
        """
        Aggregate sentiment across multiple signals for trend detection.
        
        Additional LLM call for market-wide sentiment synthesis.
        """
        if not analyses:
            return {}
        
        sentiment_counts = {}
        for analysis in analyses:
            s = analysis.final_sentiment.value
            sentiment_counts[s] = sentiment_counts.get(s, 0) + 1
        
        top_signals = sorted(analyses, key=lambda a: a.revised_confidence, reverse=True)[:5]
        top_summary = "\n".join([
            f"- {a.final_sentiment.value} (conf: {a.revised_confidence:.2f}): {a.revision_notes[:100]}"
            for a in top_signals
        ])
        
        prompt = f"""Synthesize overall market sentiment from {len(analyses)} analyzed signals:

SENTIMENT DISTRIBUTION:
{json.dumps(sentiment_counts)}

TOP 5 HIGHEST CONFIDENCE SIGNALS:
{top_summary}

Provide:
1. Overall market sentiment assessment
2. Key themes driving sentiment
3. Sentiment divergence patterns
4. Risk factors identified
5. Bull/bear case summary

Return JSON with: overall, themes, divergences, risks, bull_case, bear_case"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Synthesize individual signal sentiments into a coherent market sentiment overview.",
            step_name="sentiment_aggregation",
        )
        
        self.log.info(f"Sentiment aggregation: {sentiment_counts}")
        
        return {"distribution": sentiment_counts, "synthesis": response.content}
    
    async def detect_manipulation(self, signals: list[RawSignal]) -> list[dict[str, Any]]:
        """
        Detect potential sentiment manipulation campaigns.
        
        Analyzes patterns that suggest coordinated inauthentic behavior:
        - Similar messages from multiple accounts
        - Unusual engagement patterns
        - Bot-like posting frequency
        - Known pump-and-dump language patterns
        """
        self.log.info(f"Checking {len(signals)} signals for manipulation patterns")
        
        signal_texts = "\n".join([
            f"[{s.source.value}] @{s.author}: {s.content[:150]} | engagement: {s.engagement_score}"
            for s in signals[:50]  # Limit for token management
        ])
        
        prompt = f"""Analyze these crypto signals for manipulation patterns:

{signal_texts}

Look for:
1. Coordinated posting (similar messages, timing)
2. Bot-like behavior (high frequency, template messages)
3. Pump-and-dump language (urgency, FOMO, unrealistic targets)
4. Wash engagement (inflated likes/views ratio)
5. Shill networks (accounts promoting same token repeatedly)

Return JSON array of suspicious signals with: signal_ids, manipulation_type, confidence, evidence"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a social media manipulation detection expert. Identify coordinated inauthentic behavior in crypto social media. Be thorough but avoid false positives.",
            step_name="manipulation_detection",
        )
        
        try:
            results = json.loads(response.content)
        except json.JSONDecodeError:
            results = []
        
        if results:
            self.log.warning(f"Potential manipulation detected: {len(results)} suspicious patterns")
        
        return results if isinstance(results, list) else []
    
    async def analyze_language(self, text: str, language: str) -> dict[str, Any]:
        """
        Multi-language sentiment analysis.
        
        Supports: English, Chinese, Korean, Japanese
        Each language gets specialized analysis considering cultural context.
        """
        lang_names = {"en": "English", "zh": "Chinese", "ko": "Korean", "ja": "Japanese"}
        lang_name = lang_names.get(language, language)
        
        prompt = f"""Analyze the sentiment of this {lang_name} crypto text:

TEXT: {text}

Consider {lang_name}-specific crypto slang, cultural context, and market sentiment nuances.
Return JSON: sentiment, confidence, cultural_notes"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=f"You are a multilingual crypto sentiment analyst specializing in {lang_name} crypto communities.",
            step_name=f"lang_analysis_{language}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"sentiment": "neutral", "confidence": 0.3, "cultural_notes": ""}
    
    def get_distribution(self) -> dict[str, int]:
        """Get sentiment distribution across all analyzed signals."""
        return dict(self._sentiment_distribution)
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "analyses_completed": self._analyses_completed,
            "total_tokens": self._total_tokens,
            "sentiment_distribution": self._sentiment_distribution,
            "llm_calls": self.llm.call_count,
        }
