# 🔭 CryptoSentinel

**Multi-Agent Crypto Intelligence System** — 24/7 autonomous monitoring, sentiment analysis, and alpha detection across crypto Twitter, Telegram, and DeFi protocols.

Built with **Hermes Agent** + **MiMo v2.5 Pro**, powered by Xiaomi MiMo API.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CryptoSentinel Pipeline                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────┐   │
│  │  Scout    │──▶│  Sentiment   │──▶│  Alpha Detector  │   │
│  │  Agent    │   │  Analyzer    │   │  (Pattern Recog) │   │
│  └──────────┘   └──────────────┘   └──────────────────┘   │
│       │                                      │              │
│       ▼                                      ▼              │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────┐   │
│  │  Risk    │◀──│  Alert       │◀──│  Reporter        │   │
│  │  Engine  │   │  Engine      │   │  Agent           │   │
│  └──────────┘   └──────────────┘   └──────────────────┘   │
│                                                             │
│  ◀━━━━━━━━━━━ Orchestrator (24/7 daemon) ━━━━━━━━━━━━━━▶   │
└─────────────────────────────────────────────────────────────┘
```

## Agents

| Agent | Role | Token Usage |
|-------|------|-------------|
| **Scout** | Scans Twitter, Telegram, RSS for crypto signals | ~800K/day |
| **Sentiment** | Multi-step analysis: draft → fact-check → revise | ~1.5M/day |
| **Alpha Detector** | Pattern recognition, narrative detection | ~1.2M/day |
| **Risk Analyzer** | Contract risk scoring, rug-pull heuristics | ~1M/day |
| **Alert Engine** | Priority scoring, confidence-based alerts | ~500K/day |
| **Reporter** | Daily digests, weekly trend reports | ~1M/day |

**Total: ~6M tokens/day** (continuous 24/7 operation)

## Token Consumption Breakdown

```
Per cycle (every 30 min):
  Scout:     5 sources × 2 LLM calls × ~8K tokens  =  80K tokens
  Sentiment: 10 signals × 3-pass analysis × ~5K     = 150K tokens
  Alpha:     5 patterns × 2 LLM calls × ~6K         =  60K tokens
  Risk:      5 contracts × 2 LLM calls × ~4K        =  40K tokens
  Alert:     10 alerts × 1 LLM call × ~2K           =  20K tokens
  Reporter:  1 report × 1 LLM call × ~10K           =  10K tokens
  ─────────────────────────────────────────────────────────────
  Per cycle: ~360K tokens
  Per day (48 cycles): ~17.3M tokens
  Per month: ~519M tokens
```

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Configure
cp config/settings.yaml config/local.yaml
# Edit local.yaml with your API keys

# Run single scan
python -m src.main scan

# Run analysis
python -m src.main analyze

# Generate report
python -m src.main report

# Run 24/7 daemon
python -m src.main daemon
```

## Tech Stack

- **Runtime**: Python 3.11+
- **AI Models**: MiMo v2.5 Pro (primary), Claude Sonnet (fallback)
- **Orchestration**: Custom pipeline with stateful memory
- **Data Sources**: Twitter/X API, Telegram Bot API, RSS/Atom feeds, DeFi Llama
- **Output**: JSON alerts, Markdown reports, Telegram notifications

## Project Stats

- **Total LOC**: 4,769+ lines Python
- **Agents**: 6 specialized agents + orchestrator
- **Tests**: 8 test suites, 60+ test cases
- **Data Sources**: 5+ (Twitter, Telegram, RSS, DeFi Llama, Etherscan)

## License

MIT
