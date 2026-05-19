"""
CryptoSentinel Orchestrator - Multi-Agent Pipeline Coordinator
===============================================================
Coordinates all 6 agents in the intelligence pipeline.
Manages data flow between agents and tracks system-wide metrics.

Pipeline Flow:
  Scout → Sentiment → Alpha Detector → Risk Analyzer → Alert Engine → Reporter

Token Budget: 5-10M tokens/day across all agents
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
import uuid
import yaml
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from src.agents.scout_agent import ScoutAgent
from src.agents.sentiment_agent import SentimentAgent
from src.agents.alpha_detector import AlphaDetectorAgent
from src.agents.risk_analyzer import RiskAnalyzerAgent
from src.agents.alert_engine import AlertEngineAgent
from src.agents.reporter_agent import ReporterAgent
from src.models.data_models import (
    AlertBatch,
    AlphaSignal,
    ContractRiskScore,
    DigestReport,
    PipelineState,
    ScanResult,
    SentimentAnalysis,
)
from src.utils.llm_client import token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Multi-Agent Pipeline Orchestrator for CryptoSentinel.
    
    Coordinates the flow of data between 6 specialized agents:
    1. Scout Agent → Discovers raw signals from multiple sources
    2. Sentiment Agent → Multi-step sentiment analysis (draft → fact-check → revise)
    3. Alpha Detector → Pattern recognition for narratives and alpha signals
    4. Risk Analyzer → Smart contract risk scoring and rug-pull detection
    5. Alert Engine → Priority scoring and alert generation
    6. Reporter Agent → Daily digest and trend report generation
    
    The orchestrator manages:
    - Pipeline execution order and data flow
    - Error handling and recovery
    - Token consumption tracking
    - Daemon mode for 24/7 operation
    - Scheduled report generation
    """
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        self.log = SystemLogger.get_logger("orchestrator")
        self.config = self._load_config(config_path)
        self._pipeline_count: int = 0
        self._pipeline_history: list[PipelineState] = []
        self._running: bool = False
        
        # Initialize all agents with their specific configs
        agent_config = self.config.get("agents", {})
        
        self.scout = ScoutAgent(agent_config.get("scout", {}))
        self.sentiment = SentimentAgent(agent_config.get("sentiment", {}))
        self.alpha_detector = AlphaDetectorAgent(agent_config.get("alpha_detector", {}))
        self.risk_analyzer = RiskAnalyzerAgent(agent_config.get("risk_analyzer", {}))
        self.alert_engine = AlertEngineAgent(agent_config.get("alert_engine", {}))
        self.reporter = ReporterAgent(agent_config.get("reporter", {}))
        
        self.log.info("Orchestrator initialized with 6 agents")
    
    def _load_config(self, config_path: str) -> dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            path = Path(config_path)
            if path.exists():
                with open(path) as f:
                    return yaml.safe_load(f) or {}
        except Exception as e:
            self.log.warning(f"Config load error: {e}, using defaults")
        return {}
    
    async def run_full_pipeline(self) -> PipelineState:
        """
        Execute the complete multi-agent intelligence pipeline.
        
        Pipeline Steps:
        Step 1: Scout → Scan all data sources
        Step 2: Sentiment → Analyze signals (draft → fact-check → revise)
        Step 3: Alpha Detector → Identify narratives and alpha signals
        Step 4: Risk Analyzer → Score risk for detected tokens
        Step 5: Alert Engine → Generate priority alerts
        Step 6: Reporter → Compile daily digest
        
        Returns:
            PipelineState with all results from the pipeline
        """
        pipeline_id = str(uuid.uuid4())[:8]
        self.log.info(f"=== Starting Pipeline {pipeline_id} ===")
        start_time = time.time()
        
        state = PipelineState(
            pipeline_id=pipeline_id,
            started_at=datetime.utcnow(),
            status="running",
        )
        
        try:
            # === STEP 1: SCOUT ===
            self.log.info("Step 1/6: Scout Agent - Scanning data sources...")
            state.current_step = "scout"
            scan_result = await self.scout.scan()
            state.scan_result = scan_result
            state.steps_completed.append("scout")
            state.total_tokens_consumed += scan_result.tokens_consumed
            self.log.info(f"Scout complete: {len(scan_result.signals)} signals")
            
            # === STEP 2: SENTIMENT ===
            self.log.info("Step 2/6: Sentiment Agent - Multi-step analysis...")
            state.current_step = "sentiment"
            sentiment_results = await self.sentiment.analyze_batch(scan_result.signals)
            state.sentiment_results = sentiment_results
            state.steps_completed.append("sentiment")
            state.total_tokens_consumed += sum(a.tokens_used for a in sentiment_results)
            self.log.info(f"Sentiment complete: {len(sentiment_results)} analyses")
            
            # === STEP 3: ALPHA DETECTION ===
            self.log.info("Step 3/6: Alpha Detector - Pattern recognition...")
            state.current_step = "alpha_detection"
            detection_result = await self.alpha_detector.detect(
                scan_result.signals, sentiment_results
            )
            alpha_signals = detection_result.get("alpha_signals", [])
            state.alpha_signals = alpha_signals
            state.steps_completed.append("alpha_detection")
            state.total_tokens_consumed += detection_result.get("tokens_consumed", 0)
            self.log.info(f"Alpha detection complete: {len(alpha_signals)} signals")
            
            # === STEP 4: RISK ANALYSIS ===
            self.log.info("Step 4/6: Risk Analyzer - Contract risk scoring...")
            state.current_step = "risk_analysis"
            risk_scores = await self.risk_analyzer.analyze_tokens(alpha_signals)
            state.risk_scores = risk_scores
            state.steps_completed.append("risk_analysis")
            state.total_tokens_consumed += sum(r.tokens_used for r in risk_scores)
            self.log.info(f"Risk analysis complete: {len(risk_scores)} tokens assessed")
            
            # === STEP 5: ALERT GENERATION ===
            self.log.info("Step 5/6: Alert Engine - Generating alerts...")
            state.current_step = "alert_engine"
            alert_batch = await self.alert_engine.process(alpha_signals, risk_scores)
            state.alerts = alert_batch
            state.steps_completed.append("alert_engine")
            state.total_tokens_consumed += alert_batch.total_tokens_consumed
            self.log.info(f"Alerts generated: {len(alert_batch.alerts)}")
            
            # === STEP 6: REPORT GENERATION ===
            self.log.info("Step 6/6: Reporter Agent - Generating digest...")
            state.current_step = "reporter"
            report = await self.reporter.generate_daily_digest(state)
            state.report = report
            state.steps_completed.append("reporter")
            state.total_tokens_consumed += report.total_tokens_consumed
            self.log.info(f"Report generated: {report.total_tokens_consumed} tokens")
            
            state.status = "completed"
            
        except Exception as e:
            self.log.error(f"Pipeline error at step {state.current_step}: {e}")
            state.errors.append(f"{state.current_step}: {str(e)}")
            state.status = "error"
        
        duration = time.time() - start_time
        self._pipeline_count += 1
        self._pipeline_history.append(state)
        
        self.log.info(
            f"=== Pipeline {pipeline_id} Complete ===\n"
            f"  Duration: {duration:.1f}s\n"
            f"  Steps: {', '.join(state.steps_completed)}\n"
            f"  Signals: {len(state.scan_result.signals) if state.scan_result else 0}\n"
            f"  Alpha: {len(state.alpha_signals)}\n"
            f"  Risks: {len(state.risk_scores)}\n"
            f"  Alerts: {len(state.alerts.alerts) if state.alerts else 0}\n"
            f"  Total Tokens: {state.total_tokens_consumed:,}\n"
            f"  Status: {state.status}"
        )
        
        return state
    
    async def run_scan_only(self) -> ScanResult:
        """Run only the scout agent scan."""
        self.log.info("Running scan-only mode")
        return await self.scout.scan()
    
    async def run_analyze_only(self, signals: list | None = None) -> dict[str, Any]:
        """Run sentiment + alpha + risk analysis on existing signals."""
        self.log.info("Running analyze-only mode")
        
        if signals is None:
            # Use last scan result
            if self._pipeline_history:
                last = self._pipeline_history[-1]
                signals = last.scan_result.signals if last.scan_result else []
            else:
                self.log.warning("No signals available, running fresh scan")
                scan = await self.scout.scan()
                signals = scan.signals
        
        sentiments = await self.sentiment.analyze_batch(signals)
        detection = await self.alpha_detector.detect(signals, sentiments)
        alpha_signals = detection.get("alpha_signals", [])
        risk_scores = await self.risk_analyzer.analyze_tokens(alpha_signals)
        
        return {
            "signals": len(signals),
            "sentiments": len(sentiments),
            "alpha_signals": len(alpha_signals),
            "risk_scores": len(risk_scores),
        }
    
    async def run_report_only(self) -> DigestReport:
        """Generate a report from the latest pipeline state."""
        self.log.info("Running report-only mode")
        
        if self._pipeline_history:
            return await self.reporter.generate_daily_digest(self._pipeline_history[-1])
        else:
            self.log.warning("No pipeline history, running full pipeline first")
            state = await self.run_full_pipeline()
            return state.report if state.report else await self.reporter.generate_daily_digest(state)
    
    async def run_daemon(self, cycle_interval: int = 300) -> None:
        """
        Run the orchestrator in continuous daemon mode.
        
        Executes the full pipeline at regular intervals for 24/7 operation.
        This is the primary mode for production deployment.
        
        Token consumption in daemon mode:
        - Full pipeline every 5 minutes = ~288 cycles/day
        - ~35K tokens per cycle minimum
        - Daily total: 5-10M+ tokens
        """
        self._running = True
        self.log.info(f"Daemon mode started. Cycle interval: {cycle_interval}s")
        
        while self._running:
            try:
                state = await self.run_full_pipeline()
                
                # Generate weekly report on Mondays
                if datetime.utcnow().weekday() == 0 and datetime.utcnow().hour == 9:
                    await self.reporter.generate_weekly_trends(
                        self._pipeline_history[-7:]
                    )
                
                self.log.info(
                    f"Daemon: Next cycle in {cycle_interval}s. "
                    f"Total pipelines: {self._pipeline_count}. "
                    f"System tokens: {token_tracker.total_tokens:,}"
                )
                
                await asyncio.sleep(cycle_interval)
                
            except Exception as e:
                self.log.error(f"Daemon cycle error: {e}")
                await asyncio.sleep(60)
    
    def stop_daemon(self) -> None:
        """Stop the daemon loop."""
        self._running = False
        self.scout.stop()
        self.log.info("Daemon stopping...")
    
    def get_system_stats(self) -> dict[str, Any]:
        """Get comprehensive system statistics."""
        return {
            "system": "CryptoSentinel",
            "pipelines_completed": self._pipeline_count,
            "daemon_running": self._running,
            "token_tracker": token_tracker.get_summary(),
            "agents": {
                "scout": self.scout.get_stats(),
                "sentiment": self.sentiment.get_stats(),
                "alpha_detector": self.alpha_detector.get_stats(),
                "risk_analyzer": self.risk_analyzer.get_stats(),
                "alert_engine": self.alert_engine.get_stats(),
                "reporter": self.reporter.get_stats(),
            },
        }
