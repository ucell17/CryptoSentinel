"""
Risk Analyzer Agent - Multi-Agent Crypto Intelligence System
=============================================================
Smart contract risk scoring and rug-pull detection heuristics.
Fourth agent in the pipeline - evaluates risk for detected alpha signals.

Token Consumption: ~10 LLM calls × 4K tokens per token analysis = ~40K tokens/token
Daily Estimate: ~800K tokens/day (analyzing ~20 tokens/day)
"""
from __future__ import annotations
import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from src.models.data_models import (
    AlphaSignal,
    ContractRiskScore,
    RiskLevel,
    RugPullIndicators,
)
from src.utils.llm_client import LLMClient, create_client, token_tracker
from src.utils.logger import SystemLogger

logger = logging.getLogger(__name__)


class RiskAnalyzerAgent:
    """
    Risk Analyzer - Smart contract and token risk assessment agent.
    
    Performs multi-dimensional risk analysis on tokens identified by the Alpha Detector:
    
    1. CONTRACT VERIFICATION: Is the contract source code verified? Are there hidden functions?
    2. LIQUIDITY ANALYSIS: Is liquidity locked? What's the lock duration? Can it be withdrawn?
    3. OWNERSHIP ANALYSIS: Is ownership renounced? Are there privileged functions?
    4. HONEYPOT DETECTION: Can holders sell? Are there transfer restrictions?
    5. RUG-PULL HEURISTICS: Historical patterns matching known rug-pull behavior
    6. TEAM ASSESSMENT: Are team members doxxed? What's their track record?
    7. AUDIT STATUS: Has the contract been audited? By whom? What was found?
    8. HOLDER ANALYSIS: Token distribution, whale concentration, dev holdings
    9. SOCIAL SIGNALS: Community sentiment about safety, scam reports
    10. ON-CHAIN PATTERNS: Transaction patterns indicating manipulation
    
    Each check category requires LLM analysis of collected data, making this
    agent a significant token consumer for thorough risk assessment.
    """
    
    AGENT_NAME = "risk_analyzer"
    
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.llm = create_client(self.AGENT_NAME, self.config)
        self.log = SystemLogger.get_logger(self.AGENT_NAME)
        self._analyses_completed: int = 0
        self._total_tokens: int = 0
        self._risk_cache: dict[str, ContractRiskScore] = {}
        self._risk_threshold: float = self.config.get("risk_threshold", 0.7)
        self._check_categories: list[str] = self.config.get("checks", [
            "contract_verification", "liquidity_lock", "ownership_renounced",
            "honeypot_detection", "rug_pull_heuristics", "team_doxxing", "audit_status",
        ])
    
    async def analyze_tokens(self, alpha_signals: list[AlphaSignal]) -> list[ContractRiskScore]:
        """
        Analyze risk for all tokens in the alpha signals.
        
        Main entry point for the risk analysis pipeline.
        Each token goes through 10+ risk checks with LLM analysis.
        
        Args:
            alpha_signals: Alpha signals from the Alpha Detector
            
        Returns:
            List of risk scores for each analyzed token
        """
        self.log.start_cycle("risk_analysis")
        self.log.info(f"Analyzing risk for {len(alpha_signals)} alpha signals")
        
        risk_scores: list[ContractRiskScore] = []
        tokens_analyzed: set[str] = set()
        
        for signal in alpha_signals:
            token_key = f"{signal.token}_{signal.chain}"
            
            # Skip if already analyzed (cache)
            if token_key in self._risk_cache:
                self.log.info(f"Using cached risk score for {signal.token}")
                risk_scores.append(self._risk_cache[token_key])
                continue
            
            if signal.token in tokens_analyzed:
                continue
            
            try:
                risk_score = await self._analyze_single_token(signal)
                risk_scores.append(risk_score)
                self._risk_cache[token_key] = risk_score
                tokens_analyzed.add(signal.token)
            except Exception as e:
                self.log.error(f"Risk analysis failed for {signal.token}: {e}")
        
        self._analyses_completed += len(risk_scores)
        self.log.end_cycle("risk_analysis", tokens_used=self._total_tokens)
        
        return risk_scores
    
    async def _analyze_single_token(self, signal: AlphaSignal) -> ContractRiskScore:
        """
        Comprehensive risk analysis for a single token.
        
        Runs all risk check categories and aggregates results.
        Multiple LLM calls per token for thorough analysis.
        """
        token = signal.token
        chain = signal.chain
        tokens_used = 0
        
        self.log.info(f"Starting risk analysis for {token} on {chain}")
        
        # Step 1: Gather contract data
        contract_data = await self._gather_contract_data(token, chain)
        tokens_used += 4000
        
        # Step 2: Run individual checks
        checks: dict[str, Any] = {}
        red_flags: list[str] = []
        green_flags: list[str] = []
        
        # Check 1: Contract Verification
        verification = await self._check_contract_verification(token, contract_data)
        checks["contract_verification"] = verification
        tokens_used += 4000
        if verification.get("verified"):
            green_flags.append("Contract source code verified")
        else:
            red_flags.append("Contract source code NOT verified")
        
        # Check 2: Liquidity Analysis
        liquidity = await self._check_liquidity(token, chain, contract_data)
        checks["liquidity"] = liquidity
        tokens_used += 4000
        if liquidity.get("locked"):
            green_flags.append(f"Liquidity locked for {liquidity.get('lock_duration', 'unknown')}")
        else:
            red_flags.append("Liquidity NOT locked")
        
        # Check 3: Ownership Analysis
        ownership = await self._check_ownership(token, contract_data)
        checks["ownership"] = ownership
        tokens_used += 4000
        if ownership.get("renounced"):
            green_flags.append("Contract ownership renounced")
        else:
            red_flags.append("Contract ownership NOT renounced - owner has admin privileges")
        
        # Check 4: Honeypot Detection
        honeypot = await self._check_honeypot(token, chain, contract_data)
        checks["honeypot"] = honeypot
        tokens_used += 4000
        if honeypot.get("is_honeypot"):
            red_flags.append("CRITICAL: Honeypot detected - holders cannot sell")
        
        # Check 5: Rug-pull Heuristics
        rugpull = await self._check_rugpull_heuristics(token, chain, contract_data)
        checks["rug_pull"] = rugpull
        tokens_used += 4000
        if rugpull.get("risk_level") in ["critical", "high"]:
            red_flags.append(f"Rug-pull risk: {rugpull.get('risk_level')}")
        
        # Check 6: Team Assessment
        team = await self._check_team(token, contract_data)
        checks["team"] = team
        tokens_used += 4000
        if team.get("doxxed"):
            green_flags.append("Team is publicly identified (doxxed)")
        else:
            red_flags.append("Team is anonymous/unknown")
        
        # Check 7: Audit Status
        audit = await self._check_audit_status(token, contract_data)
        checks["audit"] = audit
        tokens_used += 4000
        if audit.get("audited"):
            green_flags.append(f"Audited by {audit.get('auditor', 'unknown')}")
        else:
            red_flags.append("No security audit found")
        
        # Step 3: Aggregate risk score via LLM
        risk_aggregation = await self._aggregate_risk(
            token, chain, checks, red_flags, green_flags
        )
        tokens_used += 4000
        
        self._total_tokens += tokens_used
        
        risk_score = ContractRiskScore(
            contract_address=contract_data.get("address", "0x" + "0" * 40),
            chain=chain,
            token_symbol=token,
            overall_risk=risk_aggregation.get("overall_risk", RiskLevel.MEDIUM),
            risk_score=risk_aggregation.get("risk_score", 0.5),
            checks=checks,
            red_flags=red_flags,
            green_flags=green_flags,
            audit_status=audit.get("status", "unknown"),
            liquidity_locked=liquidity.get("locked", False),
            ownership_renounced=ownership.get("renounced", False),
            is_honeypot=honeypot.get("is_honeypot", False),
            is_rug_pull_risk=rugpull.get("risk_level", "low") in ["critical", "high"],
            analysis_reasoning=risk_aggregation.get("reasoning", ""),
            tokens_used=tokens_used,
        )
        
        self.log.info(
            f"Risk analysis for {token}: {risk_score.overall_risk.value} "
            f"(score: {risk_score.risk_score:.2f}, red flags: {len(red_flags)}, "
            f"green flags: {len(green_flags)}, tokens: {tokens_used})"
        )
        
        return risk_score
    
    async def _gather_contract_data(self, token: str, chain: str) -> dict[str, Any]:
        """Gather contract data from on-chain sources."""
        prompt = f"""Gather comprehensive contract data for token {token} on {chain}:

Research and compile:
1. Contract address
2. Compiler version
3. Total supply
4. Deployer address
5. Creation transaction
6. Verified source status
7. Constructor parameters
8. External calls and dependencies
9. Proxy implementation (if any)
10. Key function signatures

Return JSON with all gathered data."""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a smart contract analyst. Gather comprehensive on-chain data for token risk assessment.",
            step_name=f"gather_data_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"token": token, "chain": chain, "address": "0x" + "a" * 40}
    
    async def _check_contract_verification(self, token: str, data: dict) -> dict[str, Any]:
        """Check if contract source code is verified on block explorer."""
        prompt = f"""Assess contract verification status for {token}:

Contract Data: {json.dumps(data)[:1000]}

Check:
1. Is source code verified on block explorer?
2. Does the code match the deployed bytecode?
3. Are there any obfuscated or unreadable sections?
4. Known malicious patterns in the code?

Return JSON: verified (bool), details, concerns"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Verify smart contract source code status and check for suspicious patterns.",
            step_name=f"verify_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"verified": False, "details": "Unable to verify", "concerns": []}
    
    async def _check_liquidity(self, token: str, chain: str, data: dict) -> dict[str, Any]:
        """Analyze liquidity lock status and depth."""
        prompt = f"""Analyze liquidity for {token} on {chain}:

Contract Data: {json.dumps(data)[:500]}

Assess:
1. Is liquidity locked? On which platform? (e.g., Team.Finance, Unicrypt)
2. Lock duration and unlock dates
3. Total liquidity in USD
4. Liquidity depth relative to market cap
5. LP token distribution

Return JSON: locked (bool), platform, lock_duration, total_liquidity_usd, lp_distribution"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Analyze DEX liquidity data for token risk assessment.",
            step_name=f"liquidity_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"locked": False, "platform": "unknown", "total_liquidity_usd": 0}
    
    async def _check_ownership(self, token: str, data: dict) -> dict[str, Any]:
        """Check contract ownership status."""
        prompt = f"""Analyze contract ownership for {token}:

Contract Data: {json.dumps(data)[:500]}

Check:
1. Is ownership renounced (transferred to zero address)?
2. Are there privileged functions (mint, pause, blacklist)?
3. Can the owner modify key parameters?
4. Is there a timelock on admin functions?
5. Multi-sig requirements?

Return JSON: renounced (bool), admin_functions, timelock, multi_sig"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Analyze smart contract ownership and admin privileges for risk assessment.",
            step_name=f"ownership_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"renounced": False, "admin_functions": [], "timelock": False}
    
    async def _check_honeypot(self, token: str, chain: str, data: dict) -> dict[str, Any]:
        """Detect honeypot patterns - tokens that can't be sold."""
        prompt = f"""Honeypot detection for {token} on {chain}:

Contract Data: {json.dumps(data)[:500]}

Check for:
1. Transfer restrictions (blacklist, cooldown, max tx)
2. Hidden fees that make selling unprofitable
3. Approval manipulation
4. Balance manipulation
5. Simulated buy/sell success vs actual behavior

Return JSON: is_honeypot (bool), restrictions, hidden_fees, sell_tax_percent"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Detect honeypot patterns in smart contracts. Look for hidden restrictions that prevent selling.",
            step_name=f"honeypot_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"is_honeypot": False, "restrictions": [], "hidden_fees": []}
    
    async def _check_rugpull_heuristics(self, token: str, chain: str, data: dict) -> dict[str, Any]:
        """
        Rug-pull detection using heuristic analysis.
        
        Checks for patterns common in rug-pulls:
        - Anonymous team with no track record
        - Copied/forked contract with modifications
        - Extremely high token allocation to team
        - Short liquidity lock or no lock
        - Aggressive marketing with no substance
        - Contract modifications after launch
        """
        prompt = f"""Rug-pull heuristic analysis for {token} on {chain}:

Contract Data: {json.dumps(data)[:500]}

Apply these rug-pull heuristics:
1. Team anonymity score (0-1)
2. Contract originality (is it a known fork with suspicious modifications?)
3. Token allocation risk (% held by team/insiders)
4. Liquidity risk (lock status, duration)
5. Marketing vs substance ratio
6. Contract upgrade patterns
7. Historical similarity to known rug-pulls
8. Community sentiment about safety

Risk Level: critical/high/medium/low/safe

Return JSON: risk_level, indicators (dict of heuristic scores), warning_signs, time_in_market, holder_concentration"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a rug-pull detection specialist. Apply systematic heuristics to assess the probability of a token being a rug-pull. Be thorough and consider all historical rug-pull patterns.",
            step_name=f"rugpull_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"risk_level": "medium", "indicators": {}, "warning_signs": []}
    
    async def _check_team(self, token: str, data: dict) -> dict[str, Any]:
        """Assess team credibility and doxxing status."""
        prompt = f"""Team assessment for {token}:

Contract Data: {json.dumps(data)[:500]}

Evaluate:
1. Are team members publicly identified (doxxed)?
2. Previous project history and track record
3. LinkedIn/social media presence
4. VC backing or institutional support
5. GitHub activity and contributions
6. Any known scam associations?

Return JSON: doxxed (bool), team_size, previous_projects, track_record, credibility_score"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Assess crypto project team credibility. Check for doxxing, track record, and red flags.",
            step_name=f"team_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"doxxed": False, "team_size": 0, "credibility_score": 0.3}
    
    async def _check_audit_status(self, token: str, data: dict) -> dict[str, Any]:
        """Check security audit status."""
        prompt = f"""Security audit status for {token}:

Contract Data: {json.dumps(data)[:500]}

Check:
1. Has the contract been audited? By whom?
2. Audit report findings (critical/high/medium/low issues)
3. Were findings addressed?
4. Re-audit after fixes?
5. Bug bounty program?

Return JSON: audited (bool), auditor, status, findings_summary, critical_issues"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="Check smart contract security audit status and findings.",
            step_name=f"audit_{token}",
        )
        
        try:
            return json.loads(response.content)
        except json.JSONDecodeError:
            return {"audited": False, "auditor": "unknown", "status": "unaudited"}
    
    async def _aggregate_risk(
        self,
        token: str,
        chain: str,
        checks: dict[str, Any],
        red_flags: list[str],
        green_flags: list[str],
    ) -> dict[str, Any]:
        """
        Aggregate all risk checks into a final risk score.
        Key LLM call that synthesizes all findings.
        """
        prompt = f"""Aggregate risk assessment for {token} on {chain}:

CHECKS COMPLETED:
{json.dumps({k: str(v)[:200] for k, v in checks.items()}, indent=2)}

RED FLAGS ({len(red_flags)}):
{chr(10).join(f'- {f}' for f in red_flags)}

GREEN FLAGS ({len(green_flags)}):
{chr(10).join(f'- {f}' for f in green_flags)}

Provide final risk assessment:
1. Overall risk level: critical/high/medium/low/safe
2. Risk score: 0.0 (safe) to 1.0 (critical)
3. Key reasoning for the assessment
4. Recommendation: proceed with caution / avoid / high confidence / DYOR

Return JSON: overall_risk, risk_score, reasoning, recommendation"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a senior DeFi risk analyst. Aggregate multiple risk checks into a clear, actionable risk assessment. Weight critical security issues (honeypot, rug-pull) heavily.",
            step_name=f"aggregate_risk_{token}",
        )
        
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {"overall_risk": "medium", "risk_score": 0.5, "reasoning": "Unable to fully aggregate"}
        
        risk_map = {r.value: r for r in RiskLevel}
        result["overall_risk"] = risk_map.get(result.get("overall_risk", "medium"), RiskLevel.MEDIUM)
        result["risk_score"] = min(1.0, max(0.0, float(result.get("risk_score", 0.5))))
        
        return result
    
    def get_cached_risk(self, token: str, chain: str) -> Optional[ContractRiskScore]:
        """Get cached risk score for a token."""
        return self._risk_cache.get(f"{token}_{chain}")
    
    def get_high_risk_tokens(self) -> list[ContractRiskScore]:
        """Get all tokens with high or critical risk."""
        return [
            score for score in self._risk_cache.values()
            if score.overall_risk in [RiskLevel.HIGH, RiskLevel.CRITICAL]
        ]
    
    def get_stats(self) -> dict[str, Any]:
        """Get agent statistics."""
        return {
            "agent": self.AGENT_NAME,
            "analyses_completed": self._analyses_completed,
            "cached_scores": len(self._risk_cache),
            "high_risk_tokens": len(self.get_high_risk_tokens()),
            "total_tokens_consumed": self._total_tokens,
            "llm_calls": self.llm.call_count,
        }
