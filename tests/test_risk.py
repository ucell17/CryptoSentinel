"""Tests for Risk Analyzer Agent"""
import pytest
from src.agents.risk_analyzer import RiskAnalyzer
from src.models.data_models import Signal, SignalType

@pytest.fixture
def analyzer():
    return RiskAnalyzer(api_key="test-key")

def test_analyze_contract_risk(analyzer):
    signal = Signal(
        id="test-1",
        source="twitter",
        content="New DeFi protocol launching with 1000% APY",
        author="@test",
        timestamp="2026-01-01T00:00:00Z",
        signal_type=SignalType.ALPHA,
        confidence=0.7,
        metadata={"contract": "0x1234"}
    )
    result = analyzer.analyze(signal)
    assert result is not None
    assert hasattr(result, "risk_score")
    assert 0 <= result.risk_score <= 1

def test_detect_rug_pull_signals(analyzer):
    indicators = analyzer.detect_rug_indicators({
        "liquidity_locked": False,
        "owner_renounced": False,
        "honeypot_check": True,
        "contract_verified": False
    })
    assert indicators["risk_level"] == "high"
    assert len(indicators["warnings"]) > 0

def test_score_honeypot(analyzer):
    score = analyzer.score_honeypot({
        "can_sell": False,
        "buy_tax": 10,
        "sell_tax": 99
    })
    assert score >= 0.9

def test_analyze_liquidity(analyzer):
    result = analyzer.analyze_liquidity({
        "total_liquidity_usd": 5000,
        "liquidity_age_hours": 2,
        "unique_holders": 15
    })
    assert result["risk_level"] in ["low", "medium", "high", "critical"]
