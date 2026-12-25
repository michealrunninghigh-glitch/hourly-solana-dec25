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
- **Gross-exposure state machine, asymmetric speed:** trade rarely —
  every round trip pays 10 bps fee + 5 bps slippage + pool impact.
  De-risking is decisive and fast: a broad sell-off (index −1.2%
  since start with breadth ≤ 3, −2.5% in 12h, or a weak-breadth
  −2.5% 6h drop) cuts straight to 28% gross, a crash (−6% since
  start or −7% in 12h) to 14%, with only a 5-bar cooldown between
  cuts. Re-risking is slow (12-bar cooldown) and judged on recent
  momentum plus breadth, not only on retracing the opening level,
  stepping 14% → 28% → 65% → 99%.
- **Volatility targeting:** when hourly index volatility exceeds
  0.7%, the committed gross is trimmed in proportion to the excess
  (max 25%); the trim applies to the target only, so exposure
  returns by itself when volatility normalises.
- **Allocation:** near equal weight (mild sqrt-inverse-vol base)
  with an oversold-but-stabilising tilt (24h dip vs index + 6h
  turn, volatility normalised), water-filled under the caps;
  SOL + JITOSOL cluster capped at 42%; single-name target capped
  at 24% (hard cap 25%).
- **Disaster insurance:** volatility-scaled trailing stop per held
  name (at least 10% below peak), equity drawdown breaker past
  10%, late-window trade-count insurance.

## Validation

Iterated against the kit's dev window plus anti-overfit stresses:
sign-mirrored (uptrend) window, three 72-bar sub-windows matching the
final's length, 2× fees, and correlated synthetic paths across
up/flat/down/crash/chop regimes. The design goal is beating
buy-and-hold by cutting exposure in broad sell-offs while staying
near fully invested otherwise, not by fitting the dev window.

MIT licensed. Paper trading only; no real funds.
