"""Tests for Alpha Detector Agent - Multi-Agent Crypto Intelligence System."""
import asyncio
import pytest
from datetime import datetime

from src.agents.alpha_detector import AlphaDetectorAgent
from src.models.data_models import (
    AlphaSignal, NarrativeSignal, NarrativeType,
    RawSignal, SentimentAnalysis, SentimentDraft,
    SentimentLevel, FactCheckResult, SignalSource,
)


class TestAlphaDetector:
    """Test suite for the Alpha Detector Agent."""
    
    @pytest.fixture
    def agent(self):
        return AlphaDetectorAgent(config={"provider": "mock", "min_confidence": 0.5})
    
    @pytest.fixture
    def sample_signals(self):
        return [
            RawSignal(
                id=f"alpha-{i}", source=SignalSource.TWITTER,
                content=f"$SOL looking strong with whale accumulation and AI narrative momentum",
                author=f"analyst_{i}", timestamp=datetime.utcnow(),
                mentions=["SOL", "FET"], engagement_score=0.8,
            )
            for i in range(10)
        ]
    
    @pytest.fixture
    def sample_sentiments(self, sample_signals):
        return [
            SentimentAnalysis(
                signal_id=s.id,
                draft=SentimentDraft(
                    signal_id=s.id, initial_sentiment=SentimentLevel.BULLISH,
                    confidence=0.8, reasoning="Positive signals",
                ),
                fact_check=FactCheckResult(signal_id=s.id, factual_accuracy=0.7),
                final_sentiment=SentimentLevel.BULLISH,
                revised_confidence=0.75,
            )
            for s in sample_signals
        ]
    
    def test_agent_initialization(self, agent):
        """Test alpha detector initialization."""
        assert agent.AGENT_NAME == "alpha_detector"
        assert agent._detection_count == 0
        assert agent._min_confidence == 0.5
    
    @pytest.mark.asyncio
    async def test_detect_returns_results(self, agent, sample_signals, sample_sentiments):
        """Test that detect() returns proper results."""
        result = await agent.detect(sample_signals, sample_sentiments)
        assert "narratives" in result
        assert "alpha_signals" in result
        assert "tokens_consumed" in result
    
    @pytest.mark.asyncio
    async def test_narrative_detection(self, agent, sample_signals, sample_sentiments):
        """Test narrative detection from signals."""
        result = await agent.detect(sample_signals, sample_sentiments)
        narratives = result["narratives"]
        assert isinstance(narratives, list)
    
    @pytest.mark.asyncio
    async def test_whale_pattern_detection(self, agent, sample_signals):
        """Test whale accumulation pattern detection."""
        whale_signals = [
            RawSignal(
                id="whale-1", source=SignalSource.TWITTER,
                content="Whale accumulation on $SOL. 500K SOL moved to cold storage.",
                author="whale_tracker", timestamp=datetime.utcnow(),
                mentions=["SOL"], engagement_score=0.9,
            )
        ]
        results = await agent._detect_whale_patterns(whale_signals)
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_volume_spike_detection(self, agent, sample_signals):
        """Test social volume spike detection."""
        results = await agent._detect_volume_spikes(sample_signals)
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_full_detection_pipeline(self, agent, sample_signals, sample_sentiments):
        """Test complete detection pipeline."""
        result = await agent.detect(sample_signals, sample_sentiments)
        assert isinstance(result["narratives"], list)
        assert isinstance(result["alpha_signals"], list)
        assert result["tokens_consumed"] > 0
    
    def test_get_active_narratives(self, agent):
        """Test active narratives retrieval."""
        narratives = agent.get_active_narratives()
        assert isinstance(narratives, list)
    
    def test_get_recent_alphas(self, agent):
        """Test recent alpha signals retrieval."""
        alphas = agent.get_recent_alphas(hours=24)
        assert isinstance(alphas, list)
    
    def test_format_sentiment_summary(self, agent, sample_sentiments):
        """Test sentiment summary formatting."""
        summary = agent._format_sentiment_summary(sample_sentiments)
        assert isinstance(summary, str)
        assert "bullish" in summary
    
    def test_get_stats(self, agent):
        """Test statistics retrieval."""
        stats = agent.get_stats()
        assert stats["agent"] == "alpha_detector"
        assert "detections_completed" in stats
        assert "active_narratives" in stats
