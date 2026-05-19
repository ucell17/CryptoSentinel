"""
Structured logging for CryptoSentinel multi-agent system.
Provides rich, structured logs for all agent operations.
"""
from __future__ import annotations
import logging
import sys
import time
from datetime import datetime
from typing import Any, Optional
from dataclasses import dataclass, field


@dataclass
class LogEntry:
    """Structured log entry."""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    level: str = "INFO"
    agent: str = "system"
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    tokens_used: int = 0
    duration_ms: float = 0.0


class AgentLogger:
    """Logger for a specific agent in the multi-agent pipeline."""
    
    def __init__(self, agent_name: str, log_level: str = "INFO"):
        self.agent_name = agent_name
        self.logger = logging.getLogger(f"crypto_sentinel.{agent_name}")
        self.logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        self._entries: list[LogEntry] = []
        self._cycle_start: float = 0
        
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                '%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def info(self, message: str, **kwargs: Any) -> None:
        self._log("INFO", message, **kwargs)
    
    def warning(self, message: str, **kwargs: Any) -> None:
        self._log("WARNING", message, **kwargs)
    
    def error(self, message: str, **kwargs: Any) -> None:
        self._log("ERROR", message, **kwargs)
    
    def debug(self, message: str, **kwargs: Any) -> None:
        self._log("DEBUG", message, **kwargs)
    
    def start_cycle(self, cycle_name: str) -> None:
        self._cycle_start = time.time()
        self.info(f"Starting cycle: {cycle_name}")
    
    def end_cycle(self, cycle_name: str, tokens_used: int = 0) -> float:
        duration = (time.time() - self._cycle_start) * 1000
        self.info(
            f"Completed cycle: {cycle_name} | "
            f"Duration: {duration:.0f}ms | Tokens: {tokens_used}"
        )
        return duration
    
    def log_llm_call(self, step: str, tokens: int, model: str, latency_ms: float) -> None:
        self.info(
            f"LLM call: {step} | Model: {model} | "
            f"Tokens: {tokens} | Latency: {latency_ms:.0f}ms"
        )
    
    def log_signal(self, signal_type: str, source: str, count: int) -> None:
        self.info(f"Signal: {type} from {source} | Count: {count}")
    
    def log_alert(self, priority: str, title: str) -> None:
        self.info(f"Alert [{priority.upper()}]: {title}")
    
    def _log(self, level: str, message: str, **kwargs: Any) -> None:
        entry = LogEntry(
            level=level,
            agent=self.agent_name,
            message=message,
            data=kwargs,
            tokens_used=kwargs.get("tokens_used", 0),
        )
        self._entries.append(entry)
        
        log_func = getattr(self.logger, level.lower(), self.logger.info)
        extra_info = f" | {kwargs}" if kwargs else ""
        log_func(f"[{self.agent_name}] {message}{extra_info}")
    
    @property
    def recent_entries(self) -> list[LogEntry]:
        return self._entries[-50:]
    
    @property
    def total_tokens_logged(self) -> int:
        return sum(e.tokens_used for e in self._entries)


class SystemLogger:
    """System-wide logger coordinating all agent loggers."""
    
    _loggers: dict[str, AgentLogger] = {}
    _global_entries: list[LogEntry] = []
    
    @classmethod
    def get_logger(cls, agent_name: str, log_level: str = "INFO") -> AgentLogger:
        if agent_name not in cls._loggers:
            cls._loggers[agent_name] = AgentLogger(agent_name, log_level)
        return cls._loggers[agent_name]
    
    @classmethod
    def get_all_entries(cls) -> list[LogEntry]:
        all_entries = []
        for logger in cls._loggers.values():
            all_entries.extend(logger.recent_entries)
        return sorted(all_entries, key=lambda e: e.timestamp)
    
    @classmethod
    def get_system_summary(cls) -> dict[str, Any]:
        return {
            "active_loggers": list(cls._loggers.keys()),
            "total_entries": sum(len(l.recent_entries) for l in cls._loggers.values()),
            "total_tokens": sum(l.total_tokens_logged for l in cls._loggers.values()),
        }
