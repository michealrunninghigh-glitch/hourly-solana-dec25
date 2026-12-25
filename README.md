# Hourly SOL/USDC Paper Trading Bot

![make.fun](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-ec0ccdcc.svg)
![rank](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-ec0ccdcc/michealrunninghigh-glitch/hourly-solana-dec25/rank.svg)
![reward](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-ec0ccdcc/michealrunninghigh-glitch/hourly-solana-dec25/reward.svg)

Entry for the [make.fun](https://make.fun) Hourly SOL/USDC Paper
Trading Challenge (Dec 25). Deterministic, long-only, Python standard
library only; `main.py` speaks the `agent-fun/bars-replay/v1` protocol
directly (hello / batch / orders), with no vendored code.

## Strategy

- **Starter basket:** on the first tradable bar, buy a 99% equal-weight
  basket across all seven symbols (split into eight orders, already
  past the 8-trade guardrail), so a rally from the open is never
  missed while indicators warm up.
- **Gross-exposure state machine:** trade rarely — every round trip
  pays 10 bps fee + 5 bps slippage + pool impact, and hourly name
  rotation tested worse than its fees in both trending and
  mean-reverting windows. Cut gross to 30% on a broad sell-off
  (index −2% since start with breadth ≤ 3, or −5% in 12h), to 18%
  in a crash (index −6%), re-risk only on a confirmed recovery,
  with a 14-bar cooldown between state changes.
- **Allocation:** near equal weight with a small
  oversold-but-stabilising tilt (24h dip + 6h turn, volatility
  normalised); SOL + JITOSOL cluster capped at 42%; single-name
  target capped at 24% (hard cap 25%).
- **Disaster insurance:** 18% trailing stop per held name, equity
  drawdown breaker past 12%, late-window trade-count insurance.

## Validation

Iterated against the kit's dev window plus anti-overfit stresses:
sign-mirrored (uptrend) window, three 72-bar sub-windows matching the
final's length, 2× fees, and correlated synthetic paths across
up/flat/down/crash/chop regimes. The design goal is beating
buy-and-hold by cutting exposure in broad sell-offs while staying
near fully invested otherwise, not by fitting the dev window.

MIT licensed. Paper trading only; no real funds.
