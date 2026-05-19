"""Tests for Alert Engine"""
import pytest
from src.agents.alert_engine import AlertEngine
from src.models.data_models import Signal, Alert, SignalType

@pytest.fixture
def engine():
    return AlertEngine()

def test_generate_alert(engine):
    signal = Signal(
        id="alert-1",
        source="twitter",
        content="BREAKING: Major partnership announced",
        author="@crypto_news",
        timestamp="2026-01-01T00:00:00Z",
        signal_type=SignalType.ALPHA,
        confidence=0.85,
        metadata={"token": "ETH"}
    )
    alert = engine.generate_alert(signal, risk_score=0.2)
    assert isinstance(alert, Alert)
    assert alert.priority in ["low", "medium", "high", "critical"]

def test_priority_scoring(engine):
    high = engine.calculate_priority(confidence=0.9, risk_score=0.1, sentiment=0.8)
    low = engine.calculate_priority(confidence=0.3, risk_score=0.9, sentiment=-0.5)
    assert high > low

def test_should_alert(engine):
    assert engine.should_alert(confidence=0.9, risk_score=0.1) == True
    assert engine.should_alert(confidence=0.1, risk_score=0.9) == False

def test_batch_alerts(engine):
    signals = [
        Signal(id=f"s-{i}", source="twitter", content=f"Signal {i}",
               author="@test", timestamp="2026-01-01T00:00:00Z",
               signal_type=SignalType.ALPHA, confidence=0.5 + i*0.1)
        for i in range(5)
    ]
    alerts = engine.process_batch(signals)
    assert len(alerts) <= len(signals)
