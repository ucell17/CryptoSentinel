"""Tests for Orchestrator"""
import pytest
from src.orchestrator import Orchestrator

@pytest.fixture
def orchestrator():
    return Orchestrator(api_key="test-key")

def test_initialization(orchestrator):
    assert orchestrator.agents is not None
    assert len(orchestrator.agents) == 6

def test_pipeline_stages(orchestrator):
    stages = orchestrator.get_pipeline_stages()
    assert "scout" in stages
    assert "sentiment" in stages
    assert "alpha" in stages
    assert "risk" in stages
    assert "alert" in stages
    assert "reporter" in stages

def test_run_cycle(orchestrator):
    result = orchestrator.run_cycle()
    assert result is not None
    assert "signals_processed" in result or "cycle_id" in result

def test_get_stats(orchestrator):
    stats = orchestrator.get_stats()
    assert "total_cycles" in stats
    assert "total_signals" in stats
