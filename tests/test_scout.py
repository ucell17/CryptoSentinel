"""Tests for Scout Agent - Multi-Agent Crypto Intelligence System."""
import asyncio
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.scout_agent import ScoutAgent
from src.models.data_models import RawSignal, ScanResult, SignalSource


class TestScoutAgent:
    """Test suite for the Scout Agent."""
    
    @pytest.fixture
    def agent(self):
        return ScoutAgent(config={"provider": "mock"})
    
    @pytest.fixture
    def mock_signal(self):
        return RawSignal(
            id="test-001",
            source=SignalSource.TWITTER,
            content="$SOL looking strong with whale accumulation. Price target $200.",
            author="crypto_analyst",
            timestamp=datetime.utcnow(),
            mentions=["SOL"],
            engagement_score=0.8,
        )
    
    def test_agent_initialization(self, agent):
        """Test that scout agent initializes correctly."""
        assert agent.AGENT_NAME == "scout"
        assert agent._scan_count == 0
        assert agent._total_signals == 0
        assert agent._running is False
    
    def test_agent_initialization_with_config(self):
        """Test agent with custom config."""
        config = {
            "cycle_interval_seconds": 60,
            "sources": {
                "twitter": {"accounts": ["TestAccount"]},
                "telegram": {"channels": ["test_channel"]},
                "rss": {"feeds": ["https://example.com/rss"]},
            }
        }
        agent = ScoutAgent(config=config)
        assert agent._cycle_interval == 60
        assert "TestAccount" in agent._twitter_accounts
    
    @pytest.mark.asyncio
    async def test_scan_returns_scan_result(self, agent):
        """Test that scan() returns a valid ScanResult."""
        result = await agent.scan()
        assert isinstance(result, ScanResult)
        assert result.cycle_id is not None
        assert result.timestamp is not None
        assert result.sources_checked > 0
    
    @pytest.mark.asyncio
    async def test_scan_finds_signals(self, agent):
        """Test that scan discovers signals from all sources."""
        result = await agent.scan()
        assert len(result.signals) > 0
        assert result.total_signals_found > 0
    
    @pytest.mark.asyncio
    async def test_scan_twitter(self, agent):
        """Test Twitter scanning functionality."""
        signals = await agent._scan_twitter()
        assert isinstance(signals, list)
        assert len(signals) > 0
        assert all(isinstance(s, RawSignal) for s in signals)
        assert all(s.source == SignalSource.TWITTER for s in signals)
    
    @pytest.mark.asyncio
    async def test_scan_telegram(self, agent):
        """Test Telegram scanning functionality."""
        signals = await agent._scan_telegram()
        assert isinstance(signals, list)
        assert len(signals) > 0
        assert all(s.source == SignalSource.TELEGRAM for s in signals)
    
    @pytest.mark.asyncio
    async def test_scan_rss(self, agent):
        """Test RSS feed scanning functionality."""
        signals = await agent._scan_rss()
        assert isinstance(signals, list)
        assert len(signals) > 0
        assert all(s.source == SignalSource.RSS for s in signals)
    
    def test_extract_mentions(self, agent):
        """Test token mention extraction."""
        text = "Buying more $SOL and $ETH. Also watching $FET for AI narrative."
        mentions = agent._extract_mentions(text)
        assert "SOL" in mentions
        assert "ETH" in mentions
        assert "FET" in mentions
    
    def test_extract_mentions_no_duplicates(self, agent):
        """Test that mention extraction doesn't produce duplicates."""
        text = "$SOL $SOL $SOL is going to the moon!"
        mentions = agent._extract_mentions(text)
        assert mentions.count("SOL") == 1
    
    def test_deduplicate_signals(self, agent):
        """Test signal deduplication."""
        signal1 = RawSignal(
            id="s1", source=SignalSource.TWITTER, content="Same content here",
            author="user1", timestamp=datetime.utcnow(),
        )
        signal2 = RawSignal(
            id="s2", source=SignalSource.TWITTER, content="Same content here",
            author="user2", timestamp=datetime.utcnow(),
        )
        signal3 = RawSignal(
            id="s3", source=SignalSource.TWITTER, content="Different content",
            author="user3", timestamp=datetime.utcnow(),
        )
        
        unique = agent._deduplicate([signal1, signal2, signal3])
        assert len(unique) == 2  # signal2 is duplicate of signal1
    
    def test_generate_mock_tweets(self, agent):
        """Test mock tweet generation."""
        tweets = agent._generate_mock_tweets("TestAccount", count=5)
        assert len(tweets) == 5
        assert all("text" in t for t in tweets)
        assert all("likes" in t for t in tweets)
    
    def test_generate_mock_telegram_messages(self, agent):
        """Test mock Telegram message generation."""
        messages = agent._generate_mock_telegram_messages("test_channel", count=3)
        assert len(messages) == 3
        assert all("text" in m for m in messages)
    
    def test_generate_mock_rss_articles(self, agent):
        """Test mock RSS article generation."""
        articles = agent._generate_mock_rss_articles("https://example.com/rss", count=2)
        assert len(articles) == 2
        assert all("title" in a for a in articles)
    
    def test_format_tweets(self, agent):
        """Test tweet formatting for LLM analysis."""
        tweets = [{"text": "Test tweet", "likes": 100, "retweets": 50}]
        formatted = agent._format_tweets(tweets)
        assert "Test tweet" in formatted
        assert "100" in formatted
    
    def test_stop_daemon(self, agent):
        """Test daemon stop functionality."""
        agent._running = True
        agent.stop()
        assert agent._running is False
    
    def test_get_stats(self, agent):
        """Test statistics retrieval."""
        stats = agent.get_stats()
        assert "agent" in stats
        assert stats["agent"] == "scout"
        assert "scans_completed" in stats
        assert "llm_calls" in stats
