"""Tests for Reporter Agent"""
import pytest
from src.agents.reporter_agent import ReporterAgent

@pytest.fixture
def reporter():
    return ReporterAgent(api_key="test-key")

def test_generate_daily_digest(reporter):
    alerts = [
        {"id": "a1", "priority": "high", "content": "BTC breakout", "timestamp": "2026-01-01T12:00:00Z"},
        {"id": "a2", "priority": "medium", "content": "ETH upgrade", "timestamp": "2026-01-01T13:00:00Z"},
    ]
    digest = reporter.generate_daily_digest(alerts)
    assert digest is not None
    assert "BTC" in digest or "breakout" in digest

def test_generate_weekly_report(reporter):
    data = {"alerts_count": 42, "top_signals": ["BTC", "ETH"], "avg_confidence": 0.75}
    report = reporter.generate_weekly_report(data)
    assert report is not None

def test_format_alert_summary(reporter):
    alert = {"priority": "high", "content": "Major alpha signal", "confidence": 0.9}
    summary = reporter.format_alert(alert)
    assert "high" in summary.lower() or "Major" in summary
