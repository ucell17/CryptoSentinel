"""
CryptoSentinel CLI - Multi-Agent Crypto Intelligence System
============================================================
Entry point for the CryptoSentinel system.

Usage:
    python -m src.main scan       # Run scout agent scan only
    python -m src.main analyze    # Run sentiment + alpha + risk analysis
    python -m src.main report     # Generate daily digest report
    python -m src.main daemon     # Run full pipeline in 24/7 daemon mode
    python -m src.main stats      # Show system statistics

Token Consumption:
    - scan:     ~100K tokens per scan
    - analyze:  ~500K tokens per analysis
    - report:   ~60K tokens per report
    - daemon:   5-10M tokens per day (continuous 24/7 operation)
"""
from __future__ import annotations
import asyncio
import json
import sys
import time
from typing import Any

# Optional: Use rich for beautiful terminal output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from src.orchestrator import Orchestrator
from src.utils.llm_client import token_tracker


console = Console() if HAS_RICH else None


def print_banner() -> None:
    """Print the CryptoSentinel banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                   🛡️  CryptoSentinel  🛡️                    ║
║            Multi-Agent Crypto Intelligence System            ║
║                                                              ║
║  Agents: Scout | Sentiment | Alpha | Risk | Alert | Reporter ║
║  Pipeline: Signal → Analyze → Detect → Score → Alert → Report║
║  Token Budget: 5-10M tokens/day (24/7 operation)             ║
╚══════════════════════════════════════════════════════════════╝
"""
    if console:
        console.print(Panel(banner.strip(), style="bold cyan"))
    else:
        print(banner)


def print_stats(stats: dict[str, Any]) -> None:
    """Print system statistics."""
    if console:
        table = Table(title="CryptoSentinel System Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        token_info = stats.get("token_tracker", {})
        table.add_row("Total Tokens Consumed", f"{token_info.get('total_tokens', 0):,}")
        table.add_row("Daily Tokens", f"{token_info.get('daily_tokens', 0):,}")
        table.add_row("LLM Calls Made", str(token_info.get("calls_made", 0)))
        table.add_row("Uptime (hours)", str(token_info.get("uptime_hours", 0)))
        table.add_row("Tokens/Hour", f"{token_info.get('tokens_per_hour', 0):,.0f}")
        table.add_row("Projected Daily", f"{token_info.get('projected_daily', 0):,}")
        
        table.add_row("", "")
        table.add_row("Pipelines Completed", str(stats.get("pipelines_completed", 0)))
        table.add_row("Daemon Running", str(stats.get("daemon_running", False)))
        
        table.add_row("", "")
        table.add_row("--- Agent Stats ---", "")
        for agent_name, agent_stats in stats.get("agents", {}).items():
            table.add_row(f"  {agent_name}", str(agent_stats.get("llm_calls", 0)) + " LLM calls")
        
        console.print(table)
    else:
        print("\n=== CryptoSentinel System Statistics ===")
        token_info = stats.get("token_tracker", {})
        print(f"  Total Tokens: {token_info.get('total_tokens', 0):,}")
        print(f"  Daily Tokens: {token_info.get('daily_tokens', 0):,}")
        print(f"  LLM Calls: {token_info.get('calls_made', 0)}")
        print(f"  Pipelines: {stats.get('pipelines_completed', 0)}")
        print(f"  Daemon: {stats.get('daemon_running', False)}")
        print()


async def run_scan(orchestrator: Orchestrator) -> None:
    """Run scan-only mode."""
    print("\n🔍 Running Scout Agent scan...\n")
    
    result = await orchestrator.run_scan_only()
    
    print(f"\n✅ Scan Complete!")
    print(f"   Sources checked: {result.sources_checked}")
    print(f"   Signals found: {result.total_signals_found}")
    print(f"   Duration: {result.scan_duration_seconds:.1f}s")
    print(f"   Errors: {len(result.errors)}")
    
    if result.signals:
        print(f"\n📊 Top Signals:")
        for i, signal in enumerate(sorted(result.signals, key=lambda s: s.engagement_score, reverse=True)[:5]):
            print(f"   {i+1}. [{signal.source.value}] {signal.content[:80]}...")
            print(f"      Mentions: {', '.join(signal.mentions[:5])} | Score: {signal.engagement_score:.2f}")


async def run_analyze(orchestrator: Orchestrator) -> None:
    """Run analysis mode."""
    print("\n🧠 Running Multi-Agent Analysis Pipeline...\n")
    
    result = await orchestrator.run_analyze_only()
    
    print(f"\n✅ Analysis Complete!")
    print(f"   Signals analyzed: {result.get('signals', 0)}")
    print(f"   Sentiments processed: {result.get('sentiments', 0)}")
    print(f"   Alpha signals: {result.get('alpha_signals', 0)}")
    print(f"   Risk assessments: {result.get('risk_scores', 0)}")


async def run_report(orchestrator: Orchestrator) -> None:
    """Run report generation."""
    print("\n📝 Generating Daily Digest Report...\n")
    
    report = await orchestrator.run_report_only()
    
    print(f"\n✅ Report Generated!")
    print(f"   Report ID: {report.report_id}")
    print(f"   Type: {report.report_type}")
    print(f"   Tokens consumed: {report.total_tokens_consumed:,}")
    print(f"   Content length: {len(report.content_markdown)} chars")
    
    if report.executive_summary:
        print(f"\n📋 Executive Summary:")
        print(f"   {report.executive_summary[:500]}...")


async def run_daemon(orchestrator: Orchestrator) -> None:
    """Run daemon mode for 24/7 operation."""
    print("\n🚀 Starting CryptoSentinel Daemon (24/7 Mode)...\n")
    print("   Pipeline will run continuously every 5 minutes.")
    print("   Token consumption target: 5-10M tokens/day")
    print("   Press Ctrl+C to stop.\n")
    
    try:
        await orchestrator.run_daemon(cycle_interval=300)
    except KeyboardInterrupt:
        print("\n\n🛑 Daemon stopped by user.")
        orchestrator.stop_daemon()


async def run_stats(orchestrator: Orchestrator) -> None:
    """Display system statistics."""
    stats = orchestrator.get_system_stats()
    print_stats(stats)


def main() -> None:
    """Main entry point for CryptoSentinel CLI."""
    print_banner()
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.main <command>")
        print("\nCommands:")
        print("  scan      - Run scout agent data source scan")
        print("  analyze   - Run full multi-agent analysis pipeline")
        print("  report    - Generate daily digest report")
        print("  daemon    - Run 24/7 continuous monitoring")
        print("  stats     - Show system statistics")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    orchestrator = Orchestrator()
    
    command_map = {
        "scan": run_scan,
        "analyze": run_analyze,
        "report": run_report,
        "daemon": run_daemon,
        "stats": run_stats,
    }
    
    if command not in command_map:
        print(f"Unknown command: {command}")
        print(f"Available commands: {', '.join(command_map.keys())}")
        sys.exit(1)
    
    asyncio.run(command_map[command](orchestrator))


if __name__ == "__main__":
    main()
