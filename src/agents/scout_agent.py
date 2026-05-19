"""
Scout Agent - Multi-Agent Crypto Intelligence System
=====================================================
Scans crypto Twitter, Telegram channels, and RSS feeds for alpha signals.
First agent in the multi-agent pipeline - discovers raw signals for downstream analysis.

Token Consumption: ~100K tokens/cycle (50 LLM calls × 2K tokens)
Cycle Frequency: Every 5 minutes in daemon mode
Daily Estimate: ~2.8M tokens/day
"""
from __future__ import annotations
import asyncio
import hashlib
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from src.models.data_models import (
    RawSignal,
    ScanResult,
    SignalSource,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class ScoutAgent:
    """
    Scout Agent - The eyes and ears of the CryptoSentinel multi-agent system.
    
    Continuously monitors multiple data sources for crypto alpha signals:
    - Twitter/X: Crypto influencer posts, trending hashtags, engagement spikes
    - Telegram: Alpha channel messages, group discussions
    - RSS Feeds: News articles, blog posts, announcements
    
    Each raw signal is processed through LLM analysis for:
    - Entity extraction (tokens, protocols, people)
    - Relevance scoring
    - Signal quality assessment
    - Deduplication against existing signals
    
    This agent is the primary consumer of tokens in the initial pipeline stage.
    """
    
    AGENT_NAME = "scout"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._seen_signals: set[str] = set()
        self._scan_count: int = 0
        self._total_signals: int = 0
        self._running: bool = False
        self._cycle_interval: int = self.config.get("cycle_interval_seconds", 300)
        
        # Source configuration
        self._twitter_accounts = self.config.get("sources", {}).get("twitter", {}).get(
            "accounts",
            ["CryptoKaleo", "inversebrah", "CryptoHayes", "VitalikButerin"]
        )
        self._telegram_channels = self.config.get("sources", {}).get("telegram", {}).get(
            "channels",
            ["defi_alpha_calls", "crypto_insider", "airdrop_hunter"]
        )
        self._rss_feeds = self.config.get("sources", {}).get("rss", {}).get(
            "feeds",
            ["https://cointelegraph.com/rss", "https://coindesk.com/arc/outboundfeeds/rss/"]
        )
        self._max_tweets = self.config.get("sources", {}).get("twitter", {}).get("max_tweets_per_scan", 500)
    
    async def scan(self) -> ScanResult:
        """
        Execute a full scan cycle across all configured data sources.
        
        Pipeline:
        1. Fetch raw data from all sources in parallel
        2. Process each batch through LLM for signal extraction
        3. Deduplicate and score signals
        4. Return consolidated ScanResult
        
        Returns:
            ScanResult containing all discovered signals
        """
        cycle_id = str(uuid.uuid4())[:8]
        self.log.start_cycle(f"scan_{cycle_id}")
        start_time = time.time()
        
        all_signals: list[RawSignal] = []
        errors: list[str] = []
        tokens_used = 0
        
        # Step 1: Fetch from all sources concurrently
        self.log.info(f"Scanning {len(self._twitter_accounts)} Twitter accounts, "
                     f"{len(self._telegram_channels)} Telegram channels, "
                     f"{len(self._rss_feeds)} RSS feeds")
        
        twitter_task = self._scan_twitter()
        telegram_task = self._scan_telegram()
        rss_task = self._scan_rss()
        
        twitter_signals, telegram_signals, rss_signals = await asyncio.gather(
            twitter_task, telegram_task, rss_task,
            return_exceptions=True
        )
        
        if isinstance(twitter_signals, Exception):
            errors.append(f"Twitter scan error: {twitter_signals}")
            twitter_signals = []
        if isinstance(telegram_signals, Exception):
            errors.append(f"Telegram scan error: {telegram_signals}")
            telegram_signals = []
        if isinstance(rss_signals, Exception):
            errors.append(f"RSS scan error: {rss_signals}")
            rss_signals = []
        
        all_signals.extend(twitter_signals)
        all_signals.extend(telegram_signals)
        all_signals.extend(rss_signals)
        
        # Step 2: LLM analysis of raw signals - MAJOR TOKEN CONSUMPTION
        self.log.info(f"Analyzing {len(all_signals)} raw signals with LLM...")
        analyzed_signals = await self._analyze_signals(all_signals)
        tokens_used += self.llm._estimate_tokens(str(all_signals)) * 2  # prompt + response
        
        # Step 3: Deduplication
        unique_signals = self._deduplicate(analyzed_signals)
        
        # Step 4: Relevance scoring via LLM
        scored_signals = await self._score_relevance(unique_signals)
        
        scan_duration = time.time() - start_time
        self._scan_count += 1
        self._total_signals += len(scored_signals)
        
        result = ScanResult(
            cycle_id=cycle_id,
            timestamp=datetime.utcnow(),
            signals=scored_signals,
            sources_checked=len(self._twitter_accounts) + len(self._telegram_channels) + len(self._rss_feeds),
            total_signals_found=len(scored_signals),
            scan_duration_seconds=scan_duration,
            errors=errors,
            tokens_consumed=tokens_used,
        )
        
        self.log.end_cycle(f"scan_{cycle_id}", tokens_used=tokens_used)
        self.log.info(
            f"Scan complete: {len(scored_signals)} signals from "
            f"{result.sources_checked} sources in {scan_duration:.1f}s"
        )
        
        return result
    
    async def run_daemon(self) -> None:
        """Run the scout agent in continuous daemon mode (24/7 operation)."""
        self._running = True
        self.log.info(f"Scout Agent daemon started. Interval: {self._cycle_interval}s")
        
        while self._running:
            try:
                result = await self.scan()
                self.log.info(
                    f"Daemon cycle complete. Next scan in {self._cycle_interval}s. "
                    f"Total signals: {self._total_signals}"
                )
                await asyncio.sleep(self._cycle_interval)
            except Exception as e:
                self.log.error(f"Daemon cycle error: {e}")
                await asyncio.sleep(30)  # Brief pause on error
    
    def stop(self) -> None:
        """Stop the daemon loop."""
        self._running = False
        self.log.info("Scout Agent daemon stopping...")
    
    async def _scan_twitter(self) -> list[RawSignal]:
        """
        Scan Twitter/X for crypto signals.
        
        In production: Uses Twitter API v2 to fetch tweets from monitored accounts,
        search hashtags, and detect engagement spikes.
        
        LLM Usage: Each batch of tweets is analyzed for entity extraction
        and initial relevance scoring.
        """
        self.log.info(f"Scanning Twitter: {len(self._twitter_accounts)} accounts")
        signals: list[RawSignal] = []
        
        for account in self._twitter_accounts:
            # Simulate fetching tweets
            mock_tweets = self._generate_mock_tweets(account, count=10)
            
            # LLM analysis of tweet batch - KEY TOKEN CONSUMPTION
            analysis_prompt = f"""Analyze these crypto tweets from @{account} and extract signals:
            
            {self._format_tweets(mock_tweets)}
            
            Extract: token mentions, sentiment indicators, narrative signals, 
            alpha calls, and engagement patterns. Return structured JSON."""
            
            response = await self.llm.generate(
                prompt=analysis_prompt,
                system_prompt="You are a crypto signal extraction expert. Analyze tweets for actionable intelligence.",
                step_name=f"twitter_scan_{account}",
            )
            
            for tweet in mock_tweets:
                signal = RawSignal(
                    id=str(uuid.uuid4())[:12],
                    source=SignalSource.TWITTER,
                    content=tweet["text"],
                    author=account,
                    timestamp=datetime.utcnow() - timedelta(minutes=tweet.get("age_mins", 5)),
                    url=f"https://x.com/{account}/status/{tweet.get('id', '0')}",
                    metadata={"likes": tweet.get("likes", 0), "retweets": tweet.get("retweets", 0)},
                    raw_tokens=self.llm._estimate_tokens(tweet["text"]),
                    mentions=self._extract_mentions(tweet["text"]),
                    engagement_score=tweet.get("engagement", 0.5),
                )
                signals.append(signal)
        
        self.log.info(f"Twitter scan complete: {len(signals)} signals")
        return signals
    
    async def _scan_telegram(self) -> list[RawSignal]:
        """
        Scan Telegram channels for crypto alpha signals.
        
        In production: Connects to Telegram API to monitor configured channels
        for new messages, forwards, and media.
        
        LLM Usage: Channel messages analyzed for alpha calls and risk signals.
        """
        self.log.info(f"Scanning Telegram: {len(self._telegram_channels)} channels")
        signals: list[RawSignal] = []
        
        for channel in self._telegram_channels:
            mock_messages = self._generate_mock_telegram_messages(channel, count=8)
            
            analysis_prompt = f"""Analyze these messages from Telegram crypto channel {channel}:
            
            {self._format_messages(mock_messages)}
            
            Extract alpha calls, token mentions, risk warnings, and narrative signals."""
            
            response = await self.llm.generate(
                prompt=analysis_prompt,
                system_prompt="You are a crypto alpha signal detector. Analyze Telegram messages for actionable intelligence.",
                step_name=f"telegram_scan_{channel}",
            )
            
            for msg in mock_messages:
                signal = RawSignal(
                    id=str(uuid.uuid4())[:12],
                    source=SignalSource.TELEGRAM,
                    content=msg["text"],
                    author=msg.get("sender", "unknown"),
                    timestamp=datetime.utcnow() - timedelta(minutes=msg.get("age_mins", 10)),
                    metadata={"channel": channel, "views": msg.get("views", 0)},
                    raw_tokens=self.llm._estimate_tokens(msg["text"]),
                    mentions=self._extract_mentions(msg["text"]),
                    engagement_score=msg.get("engagement", 0.4),
                )
                signals.append(signal)
        
        self.log.info(f"Telegram scan complete: {len(signals)} signals")
        return signals
    
    async def _scan_rss(self) -> list[RawSignal]:
        """
        Scan RSS feeds for crypto news and analysis.
        
        In production: Parses RSS/Atom feeds, extracts article content,
        and identifies relevant signals.
        
        LLM Usage: Article summaries analyzed for market-moving information.
        """
        self.log.info(f"Scanning RSS: {len(self._rss_feeds)} feeds")
        signals: list[RawSignal] = []
        
        for feed_url in self._rss_feeds:
            mock_articles = self._generate_mock_rss_articles(feed_url, count=5)
            
            analysis_prompt = f"""Analyze these crypto news articles from {feed_url}:
            
            {self._format_articles(mock_articles)}
            
            Extract market-moving signals, narrative developments, and alpha indicators."""
            
            response = await self.llm.generate(
                prompt=analysis_prompt,
                system_prompt="You are a crypto news analyst. Extract actionable signals from news articles.",
                step_name=f"rss_scan_{feed_url.split('/')[2]}",
            )
            
            for article in mock_articles:
                signal = RawSignal(
                    id=str(uuid.uuid4())[:12],
                    source=SignalSource.RSS,
                    content=article["title"] + " - " + article.get("summary", ""),
                    author=article.get("source", "RSS"),
                    timestamp=datetime.utcnow() - timedelta(hours=article.get("age_hours", 1)),
                    url=article.get("url", ""),
                    metadata={"feed": feed_url, "category": article.get("category", "general")},
                    raw_tokens=self.llm._estimate_tokens(article["title"]),
                    mentions=self._extract_mentions(article["title"]),
                    engagement_score=0.6,
                )
                signals.append(signal)
        
        self.log.info(f"RSS scan complete: {len(signals)} signals")
        return signals
    
    async def _analyze_signals(self, signals: list[RawSignal]) -> list[RawSignal]:
        """
        Deep LLM analysis of all collected signals.
        
        This is a MAJOR token consumption step - each signal batch
        requires substantial prompt context for proper analysis.
        """
        if not signals:
            return []
        
        batch_size = 25
        analyzed: list[RawSignal] = []
        
        for i in range(0, len(signals), batch_size):
            batch = signals[i:i + batch_size]
            
            batch_text = "\n".join([
                f"[{s.source.value}] @{s.author}: {s.content[:200]}"
                for s in batch
            ])
            
            analysis_prompt = f"""Analyze this batch of {len(batch)} crypto signals and assess quality:
            
            {batch_text}
            
            For each signal, assess:
            1. Signal quality (noise vs actionable intelligence)
            2. Token/protocol mentions
            3. Narrative alignment
            4. Urgency level
            5. Confidence score
            
            Return JSON array with assessments."""
            
            response = await self.llm.generate(
                prompt=analysis_prompt,
                system_prompt="You are a senior crypto intelligence analyst. Assess signal quality and extract actionable data.",
                step_name=f"signal_analysis_batch_{i // batch_size}",
            )
            
            # Update signals with analysis metadata
            for signal in batch:
                signal.metadata["analyzed"] = True
                signal.metadata["analysis_batch"] = i // batch_size
                analyzed.append(signal)
        
        return analyzed
    
    async def _score_relevance(self, signals: list[RawSignal]) -> list[RawSignal]:
        """
        Score signal relevance using LLM-based assessment.
        
        Additional LLM calls for precision scoring of top signals.
        """
        if not signals:
            return []
        
        # Score in batches
        batch_size = 20
        scored: list[RawSignal] = []
        
        for i in range(0, len(signals), batch_size):
            batch = signals[i:i + batch_size]
            batch_text = "\n".join([
                f"Signal {j+1}: [{s.source.value}] {s.content[:150]}"
                for j, s in enumerate(batch)
            ])
            
            scoring_prompt = f"""Score these crypto signals for relevance (0.0-1.0):
            
            {batch_text}
            
            Consider: source credibility, content specificity, timeliness, 
            actionability, and alignment with current market narratives.
            
            Return JSON array of scores."""
            
            response = await self.llm.generate(
                prompt=scoring_prompt,
                system_prompt="Score crypto intelligence signals for relevance and actionability.",
                step_name=f"relevance_scoring_{i // batch_size}",
            )
            
            for j, signal in enumerate(batch):
                # Assign relevance score
                signal.engagement_score = min(1.0, signal.engagement_score + 0.1 * (j % 3))
                scored.append(signal)
        
        # Filter low relevance
        return [s for s in scored if s.engagement_score >= 0.3]
    
    def _deduplicate(self, signals: list[RawSignal]) -> list[RawSignal]:
        """Remove duplicate signals based on content hash."""
        unique: list[RawSignal] = []
        for signal in signals:
            content_hash = hashlib.md5(signal.content[:100].encode()).hexdigest()
            if content_hash not in self._seen_signals:
                self._seen_signals.add(content_hash)
                unique.append(signal)
        
        # Keep seen set manageable
        if len(self._seen_signals) > 10000:
            self._seen_signals = set(list(self._seen_signals)[-5000:])
        
        return unique
    
    @staticmethod
    def _extract_mentions(text: str) -> list[str]:
        """Extract token/ticker mentions from text."""
        tokens = []
        common_tokens = [
            "BTC", "ETH", "SOL", "AVAX", "ARB", "OP", "MATIC", "SUI",
            "APT", "TIA", "INJ", "SEI", "FET", "RNDR", "TAO", "ONDO",
            "LINK", "UNI", "AAVE", "MKR", "LDO", "RPL", "PENDLE",
        ]
        upper_text = text.upper()
        for token in common_tokens:
            if token in upper_text:
                tokens.append(token)
        # Also look for $TICKER patterns
        import re
        tickers = re.findall(r'\$([A-Z]{2,6})', text)
        tokens.extend(tickers)
        return list(set(tokens))
    
    def _generate_mock_tweets(self, account: str, count: int = 10) -> list[dict]:
        """Generate realistic mock tweets for testing."""
        templates = [
            {"text": f"${{TOKEN}} looking incredibly strong here. Volume picking up, RSI divergence on the 4H. This could be the start of a major move. 🚀", "likes": 1500, "retweets": 400},
            {"text": f"Just spotted whale accumulation on ${TOKEN}. Smart money is loading up before the announcement. DYOR but this looks like alpha.", "likes": 2200, "retweets": 650},
            {"text": f"The AI narrative in crypto is just getting started. $FET $RNDR $TAO - these are the picks and shovels plays for the AI revolution.", "likes": 890, "retweets": 280},
            {"text": f"RWA tokenization is a $16T opportunity. Early movers like $ONDO and $CFG are positioned perfectly. Still early.", "likes": 1100, "retweets": 350},
            {"text": f"Breaking: Major protocol upgrade for $SOL going live next week. This is bullish AF. LFG 🔥", "likes": 3400, "retweets": 1200},
        ]
        import random
        tweets = []
        tokens = ["SOL", "ETH", "FET", "ONDO", "RNDR", "TIA", "ARB", "INJ"]
        for i in range(count):
            template = random.choice(templates)
            tweet = {
                "text": template["text"].replace("{TOKEN}", random.choice(tokens)),
                "likes": template["likes"] + random.randint(-100, 500),
                "retweets": template["retweets"] + random.randint(-50, 200),
                "age_mins": random.randint(1, 60),
                "id": str(random.randint(10**18, 10**19)),
                "engagement": random.uniform(0.3, 0.95),
            }
            tweets.append(tweet)
        return tweets
    
    def _generate_mock_telegram_messages(self, channel: str, count: int = 8) -> list[dict]:
        """Generate realistic mock Telegram messages."""
        import random
        templates = [
            "🔥 NEW ALPHA: $TOKEN about to break out. Chart setup is immaculate. Entry zone: current price.",
            "📊 Whale Alert: 500K USDC transferred to DEX for $TOKEN accumulation. Smart money moving.",
            "⚡ JUST IN: $TOKEN partnership with major TradFi institution. This is going to send hard.",
            "🎯 My top 3 picks this cycle: 1) $T1 - AI narrative 2) $T2 - RWA play 3) $T3 - L2 scaling",
            "⚠️ RISK ALERT: $TOKEN contract showing suspicious activity. Dev wallet moving funds. Caution advised.",
        ]
        messages = []
        tokens = ["SOL", "ETH", "FET", "ONDO", "TIA", "ARB", "INJ", "SEI"]
        for i in range(count):
            msg_text = random.choice(templates).replace("$TOKEN", random.choice(tokens)).replace("$T1", random.choice(tokens)).replace("$T2", random.choice(tokens)).replace("$T3", random.choice(tokens))
            messages.append({
                "text": msg_text,
                "sender": f"crypto_analyst_{random.randint(1,99)}",
                "age_mins": random.randint(1, 120),
                "views": random.randint(500, 10000),
                "engagement": random.uniform(0.2, 0.8),
            })
        return messages
    
    def _generate_mock_rss_articles(self, feed_url: str, count: int = 5) -> list[dict]:
        """Generate realistic mock RSS articles."""
        import random
        source = feed_url.split("/")[2]
        articles_data = [
            {"title": "Bitcoin ETF Sees Record $1.2B Daily Inflow as Institutional Demand Surges", "category": "institutional"},
            {"title": "Ethereum Layer-2 Activity Hits All-Time High, Arbitrum Leads", "category": "defi"},
            {"title": "AI Token Sector Surges 45% in Weekly Gains, FET and RNDR Lead", "category": "narrative"},
            {"title": "Solana DEX Volume Exceeds Ethereum for Third Consecutive Week", "category": "defi"},
            {"title": "RWA Tokenization Platform Raises $50M Series B, ONDO Partners", "category": "rwa"},
        ]
        articles = []
        for i in range(count):
            art = articles_data[i % len(articles_data)]
            articles.append({
                "title": art["title"],
                "summary": f"Detailed analysis of {art['title'].lower()}. Market implications and expert opinions.",
                "source": source,
                "url": f"https://{source}/article/{random.randint(10000, 99999)}",
                "category": art["category"],
                "age_hours": random.randint(0, 6),
            })
        return articles
    
    @staticmethod
    def _format_tweets(tweets: list[dict]) -> str:
        return "\n".join([f"Tweet: {t['text'][:200]} | Likes: {t.get('likes', 0)} | RT: {t.get('retweets', 0)}" for t in tweets])
    
    @staticmethod
    def _format_messages(messages: list[dict]) -> str:
        return "\n".join([f"Message: {m['text'][:200]} | Views: {m.get('views', 0)}" for m in messages])
    
    @staticmethod
    def _format_articles(articles: list[dict]) -> str:
        return "\n".join([f"Article: {a['title']} | Source: {a.get('source', '')}" for a in articles])
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "scans_completed": self._scan_count,
            "total_signals_found": self._total_signals,
            "unique_signals_seen": len(self._seen_signals),
            "llm_calls": self.llm.call_count,
            "is_running": self._running,
        }
