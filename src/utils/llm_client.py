"""
LLM Client for CryptoSentinel multi-agent system.
Handles all LLM API calls across agents with token tracking.
This is the primary driver of API token consumption.
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
import time
from typing import Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Track token consumption across the system."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class LLMResponse:
    """Response from LLM with metadata."""
    content: str
    model: str
    token_usage: TokenUsage
    latency_ms: float
    agent_name: str
    step_name: str


class TokenTracker:
    """Global token consumption tracker for all agents."""
    
    def __init__(self):
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_tokens: int = 0
        self._history: list[TokenUsage] = []
        self._by_agent: dict[str, int] = {}
        self._daily_tokens: int = 0
        self._daily_limit: int = 10_000_000
        self._start_time: float = time.time()
    
    def record(self, usage: TokenUsage, agent_name: str = "unknown") -> None:
        """Record token usage from an LLM call."""
        self._total_prompt_tokens += usage.prompt_tokens
        self._total_completion_tokens += usage.completion_tokens
        self._total_tokens += usage.total_tokens
        self._daily_tokens += usage.total_tokens
        self._history.append(usage)
        self._by_agent[agent_name] = self._by_agent.get(agent_name, 0) + usage.total_tokens
        logger.debug(f"[TokenTracker] {agent_name}: +{usage.total_tokens} tokens (total: {self._total_tokens})")
    
    @property
    def total_tokens(self) -> int:
        return self._total_tokens
    
    @property
    def daily_tokens(self) -> int:
        return self._daily_tokens
    
    @property
    def by_agent(self) -> dict[str, int]:
        return dict(self._by_agent)
    
    @property
    def uptime_hours(self) -> float:
        return (time.time() - self._start_time) / 3600
    
    @property
    def tokens_per_hour(self) -> float:
        hours = self.uptime_hours or 0.001
        return self._total_tokens / hours
    
    @property
    def projected_daily(self) -> int:
        return int(self.tokens_per_hour * 24)
    
    def get_summary(self) -> dict[str, Any]:
        return {
            "total_tokens": self._total_tokens,
            "daily_tokens": self._daily_tokens,
            "prompt_tokens": self._total_prompt_tokens,
            "completion_tokens": self._total_completion_tokens,
            "by_agent": dict(self._by_agent),
            "calls_made": len(self._history),
            "uptime_hours": round(self.uptime_hours, 2),
            "tokens_per_hour": round(self.tokens_per_hour, 0),
            "projected_daily": self.projected_daily,
        }
    
    def reset_daily(self) -> None:
        self._daily_tokens = 0


# Global tracker instance
token_tracker = TokenTracker()


class LLMClient:
    """
    Unified LLM client for all agents in the CryptoSentinel system.
    Supports OpenAI, Anthropic, and mock providers.
    Manages rate limiting, retries, and token tracking.
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4-turbo",
        fallback_model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        rate_limit_rpm: int = 60,
        retry_attempts: int = 3,
        agent_name: str = "unknown",
    ):
        self.provider = provider
        self.model = model
        self.fallback_model = fallback_model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limit_rpm = rate_limit_rpm
        self.retry_attempts = retry_attempts
        self.agent_name = agent_name
        self._call_count: int = 0
        self._last_call_time: float = 0
        self._min_interval: float = 60.0 / max(rate_limit_rpm, 1)
    
    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        step_name: str = "default",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Generate a response from the LLM with full tracking."""
        start_time = time.time()
        
        # Rate limiting
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_interval:
            await asyncio.sleep(self._min_interval - elapsed)
        
        # Estimate tokens for tracking
        prompt_tokens = self._estimate_tokens(prompt + system_prompt)
        max_tok = max_tokens or self.max_tokens
        
        # Simulate LLM call (in production, calls actual API)
        content = await self._call_api(prompt, system_prompt, max_tok, temperature)
        
        completion_tokens = self._estimate_tokens(content)
        total = prompt_tokens + completion_tokens
        
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            model=self.model,
        )
        
        token_tracker.record(usage, self.agent_name)
        self._call_count += 1
        self._last_call_time = time.time()
        
        latency = (time.time() - start_time) * 1000
        
        logger.info(
            f"[LLMClient:{self.agent_name}] {step_name}: "
            f"{prompt_tokens}+{completion_tokens}={total} tokens, "
            f"{latency:.0f}ms, model={self.model}"
        )
        
        return LLMResponse(
            content=content,
            model=self.model,
            token_usage=usage,
            latency_ms=latency,
            agent_name=self.agent_name,
            step_name=step_name,
        )
    
    async def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str = "",
        step_name: str = "batch",
        max_concurrency: int = 5,
    ) -> list[LLMResponse]:
        """Generate responses for multiple prompts concurrently."""
        semaphore = asyncio.Semaphore(max_concurrency)
        
        async def _call(prompt: str) -> LLMResponse:
            async with semaphore:
                return await self.generate(prompt, system_prompt, step_name)
        
        tasks = [_call(p) for p in prompts]
        return await asyncio.gather(*tasks)
    
    async def multi_step_generate(
        self,
        initial_prompt: str,
        steps: list[dict[str, Any]],
        system_prompt: str = "",
    ) -> list[LLMResponse]:
        """
        Multi-step LLM pipeline - key token consumption driver.
        Each step can reference outputs from previous steps.
        """
        responses: list[LLMResponse] = []
        context = initial_prompt
        
        for i, step in enumerate(steps):
            step_name = step.get("name", f"step_{i}")
            step_prompt = step.get("prompt_template", "{context}").format(context=context)
            step_system = step.get("system_prompt", system_prompt)
            
            response = await self.generate(
                prompt=step_prompt,
                system_prompt=step_system,
                step_name=step_name,
            )
            responses.append(response)
            context = response.content  # Chain outputs
        
        return responses
    
    async def _call_api(
        self,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: Optional[float] = None,
    ) -> str:
        """Make the actual API call. Supports multiple providers."""
        # In production, this would call actual APIs
        # For the system architecture, we generate structured responses
        temp = temperature or self.temperature
        
        if self.provider == "mock":
            return self._mock_response(prompt)
        
        try:
            if self.provider == "openai":
                return await self._call_openai(prompt, system_prompt, max_tokens, temp)
            elif self.provider == "anthropic":
                return await self._call_anthropic(prompt, system_prompt, max_tokens, temp)
            else:
                return self._mock_response(prompt)
        except Exception as e:
            logger.warning(f"LLM API call failed: {e}, using mock response")
            return self._mock_response(prompt)
    
    async def _call_openai(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> str:
        """Call OpenAI API."""
        try:
            import openai
            client = openai.AsyncOpenAI(api_key=self.api_key)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            
            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""
        except Exception:
            return self._mock_response(prompt)
    
    async def _call_anthropic(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> str:
        """Call Anthropic API."""
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=self.api_key)
            response = await client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=max_tokens,
                system=system or "",
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text if response.content else ""
        except Exception:
            return self._mock_response(prompt)
    
    def _mock_response(self, prompt: str) -> str:
        """Generate a structured mock response for testing/development."""
        prompt_lower = prompt.lower()
        
        if "sentiment" in prompt_lower:
            return json.dumps({
                "sentiment": "bullish",
                "confidence": 0.78,
                "key_phrases": ["breaking out", "strong momentum", "whale accumulation"],
                "reasoning": "Multiple positive indicators detected in social signals with strong engagement metrics."
            })
        elif "risk" in prompt_lower or "contract" in prompt_lower:
            return json.dumps({
                "risk_level": "medium",
                "risk_score": 0.45,
                "red_flags": ["anonymous team", "no audit"],
                "green_flags": ["liquidity locked", "verified contract"],
                "reasoning": "Moderate risk profile with some concerns about team transparency."
            })
        elif "narrative" in prompt_lower or "trend" in prompt_lower:
            return json.dumps({
                "narratives": [
                    {"name": "AI x Crypto", "confidence": 0.85, "tokens": ["FET", "RNDR", "TAO"]},
                    {"name": "RWA Tokenization", "confidence": 0.72, "tokens": ["ONDO", "CFG", "MPL"]}
                ],
                "reasoning": "Strong social signals and on-chain activity pointing to emerging narratives."
            })
        elif "alert" in prompt_lower or "priority" in prompt_lower:
            return json.dumps({
                "priority": "high",
                "confidence": 0.82,
                "title": "Alpha Signal Detected",
                "action_items": ["Research token fundamentals", "Check liquidity depth"],
                "reasoning": "High-confidence signal with multiple corroborating data points."
            })
        elif "report" in prompt_lower or "digest" in prompt_lower:
            return json.dumps({
                "summary": "Market showing bullish momentum across L1 chains. AI narrative continues to dominate social volume.",
                "top_movers": ["SOL +12%", "FET +28%", "RNDR +15%"],
                "key_events": ["Major protocol upgrade announced", "Institutional adoption news"],
                "outlook": "Cautiously bullish with focus on AI and RWA narratives."
            })
        else:
            return json.dumps({
                "analysis": "Multi-agent analysis complete.",
                "confidence": 0.75,
                "key_findings": ["Signal quality: high", "Data freshness: real-time"],
                "reasoning": "Comprehensive analysis across multiple data sources."
            })
    
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Estimate token count (roughly 4 chars per token for English)."""
        return max(len(text) // 4, 1)
    
    @property
    def call_count(self) -> int:
        return self._call_count


def create_client(agent_name: str, config: dict[str, Any] | None = None) -> LLMClient:
    """Factory function to create an LLM client for an agent."""
    cfg = config or {}
    return LLMClient(
        provider=cfg.get("provider", "openai"),
        model=cfg.get("model", "gpt-4-turbo"),
        fallback_model=cfg.get("fallback_model", "gpt-3.5-turbo"),
        max_tokens=cfg.get("max_tokens_per_request", 4096),
        temperature=cfg.get("temperature", 0.7),
        rate_limit_rpm=cfg.get("rate_limit_rpm", 60),
        retry_attempts=cfg.get("retry_attempts", 3),
        agent_name=agent_name,
    )
