"""Tests for Sentiment Agent - Multi-Agent Crypto Intelligence System."""
import asyncio
import pytest
from datetime import datetime

from src.agents.sentiment_agent import SentimentAgent
from src.models.data_models import (
    RawSignal, SentimentAnalysis, SentimentDraft,
    SentimentLevel, FactCheckResult, SignalSource,
)


class TestSentimentAgent:
    """Test suite for the Sentiment Agent multi-step pipeline."""
    
    @pytest.fixture
    def agent(self):
        return SentimentAgent(config={"provider": "mock", "batch_size": 5})
    
    @pytest.fixture
    def bullish_signal(self):
        return RawSignal(
            id="sent-001",
            source=SignalSource.TWITTER,
            content="$SOL breaking out with massive volume. Whale accumulation detected. Target $200! 🚀",
            author="alpha_caller",
            timestamp=datetime.utcnow(),
            mentions=["SOL"],
            engagement_score=0.9,
        )
    
    @pytest.fixture
    def bearish_signal(self):
        return RawSignal(
            id="sent-002",
            source=SignalSource.TELEGRAM,
            content="⚠️ WARNING: $TOKEN showing rug-pull signs. Dev wallet moving funds. Get out now!",
            author="safety_alert",
            timestamp=datetime.utcnow(),
            mentions=["TOKEN"],
            engagement_score=0.7,
        )
    
    def test_agent_initialization(self, agent):
        """Test sentiment agent initialization."""
        assert agent.AGENT_NAME == "sentiment"
        assert agent._analyses_completed == 0
        assert agent._batch_size == 5
    
    @pytest.mark.asyncio
    async def test_analyze_single_returns_analysis(self, agent, bullish_signal):
        """Test single signal analysis returns proper SentimentAnalysis."""
        result = await agent.analyze_single(bullish_signal)
        assert isinstance(result, SentimentAnalysis)
        assert result.signal_id == bullish_signal.id
        assert isinstance(result.final_sentiment, SentimentLevel)
        assert 0.0 <= result.revised_confidence <= 1.0
        assert result.tokens_used > 0
    
    @pytest.mark.asyncio
    async def test_analyze_single_has_all_steps(self, agent, bullish_signal):
        """Test that analysis includes all 3 pipeline steps."""
        result = await agent.analyze_single(bullish_signal)
        assert result.draft is not None
        assert result.fact_check is not None
        assert len(result.analysis_steps) == 3
        assert "draft" in result.analysis_steps
        assert "fact_check" in result.analysis_steps
        assert "revise" in result.analysis_steps
    
    @pytest.mark.asyncio
    async def test_draft_step(self, agent, bullish_signal):
        """Test the draft sentiment step."""
        draft = await agent._step_draft(bullish_signal)
        assert isinstance(draft, SentimentDraft)
        assert draft.signal_id == bullish_signal.id
        assert isinstance(draft.initial_sentiment, SentimentLevel)
        assert 0.0 <= draft.confidence <= 1.0
    
    @pytest.mark.asyncio
    async def test_factcheck_step(self, agent, bullish_signal):
        """Test the fact-checking step."""
        draft = await agent._step_draft(bullish_signal)
        fact_check = await agent._step_factcheck(bullish_signal, draft)
        assert isinstance(fact_check, FactCheckResult)
        assert fact_check.signal_id == bullish_signal.id
        assert 0.0 <= fact_check.factual_accuracy <= 1.0
    
    @pytest.mark.asyncio
    async def test_revise_step(self, agent, bullish_signal):
        """Test the sentiment revision step."""
        draft = await agent._step_draft(bullish_signal)
        fact_check = await agent._step_factcheck(bullish_signal, draft)
        revision = await agent._step_revise(bullish_signal, draft, fact_check)
        assert isinstance(revision, dict)
        assert "sentiment" in revision
        assert "confidence" in revision
    
    @pytest.mark.asyncio
    async def test_batch_analysis(self, agent, bullish_signal, bearish_signal):
        """Test batch sentiment analysis."""
        signals = [bullish_signal, bearish_signal]
        results = await agent.analyze_batch(signals)
        assert len(results) == 2
        assert all(isinstance(r, SentimentAnalysis) for r in results)
    
    @pytest.mark.asyncio
    async def test_manipulation_detection(self, agent):
        """Test manipulation pattern detection."""
        signals = [
            RawSignal(
                id=f"manip-{i}", source=SignalSource.TWITTER,
                content=f"$SCAM going 100x guaranteed! Buy now before it's too late! 🚀🚀🚀",
                author=f"bot_{i}", timestamp=datetime.utcnow(),
                mentions=["SCAM"], engagement_score=0.9,
            )
            for i in range(5)
        ]
        results = await agent.detect_manipulation(signals)
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_language_analysis(self, agent):
        """Test multi-language sentiment analysis."""
        result = await agent.analyze_language("比特币价格暴涨", "zh")
        assert isinstance(result, dict)
        assert "sentiment" in result
    
    def test_sentiment_distribution(self, agent):
        """Test sentiment distribution tracking."""
        dist = agent.get_distribution()
        assert isinstance(dist, dict)
        assert all(level.value in dist for level in SentimentLevel)
    
    def test_get_stats(self, agent):
        """Test statistics retrieval."""
        stats = agent.get_stats()
        assert stats["agent"] == "sentiment"
        assert "analyses_completed" in stats
        assert "total_tokens" in stats
        assert "sentiment_distribution" in stats
