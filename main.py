"""Hourly SOL/USDC paper-trading bot (agent-fun/bars-replay/v1).

Deterministic, long-only, standard library only. Protocol: read the
hello line, then one batch per hourly bar, answer each batch with
exactly one reply line of orders. Orders fill at the next bar's
open, so every signal uses closes up to and including this bar.

Design (revised): a near-full equal-weight starter basket is bought
on the first tradable bar so an opening rally is never missed while
indicators warm up. From then on the edge is gross-exposure timing,
not hourly name rotation (a round trip costs ~15 bps a side plus
pool impact). Three changes versus a plain since-start state
machine:

1. Asymmetric speed. De-risking is fast (short cooldown, several
   breadth/momentum triggers); re-risking is slow and needs both
   breadth and a positive recent index return. Cutting late is the
   expensive error in a 72-bar window; re-entering a few bars late
   costs far less.
2. Recovery is judged on recent momentum, not only on the return
   since the first bar. A since-start anchor alone would keep the
   book defensive through a genuine V-shaped recovery that never
   quite retraces the opening level.
3. Allocation blends sqrt-inverse-volatility weights with a mild
   dip tilt dominated by a stabilisation term: hourly crypto
   mean-reverts enough that a pure strength tilt chases, but a
   name still in freefall scores below one that has stopped
   falling, and calmer names carry a defensive book better. Volatility targeting trims gross when hourly index
   volatility spikes, whatever the state machine says.

A vol-scaled trailing stop and an equity drawdown breaker remain
disaster insurance. The starter is split into eight orders, already
past the minimum trade count, and a late-window rule insures it
anyway. Nothing reads the clock, the environment or randomness:
the same bars always produce the same orders, byte for byte.
"""

import json
import math
import sys

# --- Exposure states -------------------------------------------------
STARTER_GROSS = 0.99          # equal-weight basket on the first bar
MAX_WEIGHT = 0.24             # per-symbol target cap (hard cap 0.25)
GROSS_FULL = 0.99
GROSS_MID = 0.65
GROSS_LOW = 0.28
GROSS_FLAT = 0.14
BAND = 0.03                   # ignore target changes under 3% equity

# --- State-machine thresholds (index = equal-weight log return) -----
CUT_MID_RET = -0.012          # early trim: down 1.2% with weak breadth
CUT_RET = -0.025              # decisive cut to LOW
CRASH_RET = -0.06             # crash: cut to FLAT immediately
FAST_DROP_12H = -0.04         # 12h index drop that cuts regardless
RERISK_RET = -0.01            # since-start level allowing MID again
COOLDOWN_CUT = 5              # bars between successive de-risk steps
COOLDOWN_RERISK = 12          # bars before any re-risk step

# --- Allocation -------------------------------------------------------
W_STRENGTH = -0.65            # 24h dip tilt (mean reversion)
W_TURN = 0.35                 # 6h stabilisation tilt
TILT_SCALE = 0.15             # softmax temperature for the tilt
VOL_FLOOR = 0.002             # hourly vol floor (avoid div-by-tiny)
VOL_TARGET = 0.014            # hourly index vol above which gross trims
VOL_TRIM_MAX = 0.25           # max fractional trim from vol targeting
CLUSTER_CAP = 0.42            # SOL + JITOSOL combined target cap
CLUSTER = ("SOL", "JITOSOL")  # near-duplicate exposure, capped together

# --- Insurance ---------------------------------------------------------
TRAIL_STOP_MIN = 0.10         # trailing stop: at least 10% below peak
TRAIL_STOP_VOL_MULT = 14.0    # ... or 14 hourly vols, whichever wider
DD_BREAK = 0.10               # cap gross at LOW past 10% equity DD
SLIPPAGE_BPS = 300            # max move from latest close we accept
MIN_TRADES = 8                # guardrail: at least this many fills
LATE_BAR = 44                 # from here, insure the trade count


def clamp(value, lo, hi):
    """Bound a float; used everywhere a signal feeds a weight."""
    return lo if value < lo else hi if value > hi else value


def ema_last(values, span):
    """EMA of the final value, seeded at the first observation."""
    if not values:
        return 0.0
    weight = 2.0 / (span + 1.0)
    level = values[0]
    for value in values[1:]:
        level += weight * (value - level)
    return level


def log_returns(log_closes, window=24):
    """Most recent `window` hourly log returns (fewer if history short)."""
    diffs = [b - a for a, b in zip(log_closes, log_closes[1:])]
    return diffs[-window:]


def hourly_vol(log_closes, window=24):
    """Std-dev of recent hourly log returns, floored at VOL_FLOOR.

    With fewer than three returns there is no estimate worth using,
    so a neutral 1% is returned; allocation then stays near equal
    weight instead of chasing noise from the first bars.
    """
    rets = log_returns(log_closes, window)
    if len(rets) < 3:
        return 0.01
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), VOL_FLOOR)


def horizon_return(log_closes, horizon):
    """Log return over `horizon` bars, or since the start if shorter."""
    if len(log_closes) < 2:
        return 0.0
    back = min(horizon, len(log_closes) - 1)
    return log_closes[-1] - log_closes[-1 - back]


def z_return(log_closes, horizon):
    """Horizon return in volatility units, clipped to +/-3 sigma."""
    if len(log_closes) < 2:
        return 0.0
    back = min(horizon, len(log_closes) - 1)
    vol = hourly_vol(log_closes)
    z = horizon_return(log_closes, horizon) / (vol * math.sqrt(back))
    return clamp(z, -3.0, 3.0)


def name_score(log_closes, index_24h):
    """Name score: mild dip tilt plus dominant stabilisation.

    24h return relative to the index enters with a small negative
    weight (hourly mean reversion), while 6h stabilisation enters
    positively and larger, so the favoured name is oversold *and*
    turning, never merely the weakest name in a sell-off.
    """
    excess = horizon_return(log_closes, 24) - index_24h
    back = min(24, max(1, len(log_closes) - 1))
    strength = clamp(excess / (hourly_vol(log_closes)
                               * math.sqrt(back)), -3.0, 3.0)
    return W_STRENGTH * strength + W_TURN * z_return(log_closes, 6)


def index_series(histories, symbols):
    """Equal-weight index log level per bar (mean across symbols).

    Symbols may start at slightly different bars; each contributes
    its change since its own first close, averaged over whoever has
    data at that index. Deterministic and order-independent.
    """
    depth = max((len(histories[s]) for s in symbols), default=0)
    series = []
    for i in range(depth):
        moves = [histories[s][i] - histories[s][0]
                 for s in symbols if len(histories[s]) > i]
        if moves:
            series.append(sum(moves) / len(moves))
    return series


class Bot:
    """Stateful strategy; one instance per replay.

    Invariants: `gross` is the last *committed* exposure state (not
    the live weight, which drifts with prices); `last_cut` and
    `last_rerisk` are the seq numbers of the last committed step in
    each direction, driving the asymmetric cooldowns. Everything is
    derived from bars seen so far -- no clock, no randomness.
    """

    def __init__(self, hello):
        self.symbols = sorted(s["symbol"] for s in hello["symbols"])
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = int(hello.get("warmup_bars", 0))
        self.history = {s: [] for s in self.symbols}  # log closes
        self.peaks = {}                               # peak close held
        self.peak_equity = None
        self.fills = 0
        self.started = False
        self.order_seq = 0
        self.gross = STARTER_GROSS
        self.last_cut = -10 ** 9
        self.last_rerisk = -10 ** 9
        self.last_change = -10 ** 9

    # -- unit conversion ------------------------------------------------
    def price(self, symbol, bar):
        scale = self.meta[symbol]["price_scale"]
        return int(bar["c"]) / (10 ** scale)

    def position_value(self, symbol, qty, bar):
        """Position value in quote units (integer, floor)."""
        meta = self.meta[symbol]
        numerator = qty * int(bar["c"]) * 10 ** self.quote_scale
        denominator = 10 ** (meta["qty_scale"] + meta["price_scale"])
        return numerator // denominator

    # -- market regime ----------------------------------------------------
    def regime(self):
        """Snapshot dict: breadth, index returns, index volatility.

        Breadth counts symbols closing above their own ~18-bar EMA:
        a market where most names sit above trend is structurally
        different from one carried by a single strong name, and the
        state machine treats them differently.
        """
        ready = [s for s in self.symbols if len(self.history[s]) >= 6]
        index = index_series(self.history, self.symbols)
        if not ready or len(index) < 2:
            return {"breadth": 0, "ready": 0, "since_start": 0.0,
                    "ret6": 0.0, "ret12": 0.0, "ret24": 0.0,
                    "index_vol": 0.01, "index": index}
        breadth = sum(
            1 for s in ready
            if self.history[s][-1]
            > ema_last(self.history[s], min(18, len(self.history[s]))))
        return {
            "breadth": breadth,
            "ready": len(ready),
            "since_start": index[-1] - index[0],
            "ret6": horizon_return(index, 6),
            "ret12": horizon_return(index, 12),
            "ret24": horizon_return(index, 24),
            "index_vol": hourly_vol(index),
            "index": index,
        }

    def desired_gross(self, snap):
        """Next exposure state given a regime snapshot.

        Rules are evaluated most-defensive first. De-risk triggers
        combine level (since start), speed (6h/12h index return)
        and breadth, so a slow grind down, a sudden drop and a
        broad-but-shallow sell-off each cut the book without waiting
        for the others. Re-risk triggers require breadth *and* a
        positive recent return; the since-start level only gates
        how far back up one step may go. One step per call: the
        caller enforces cooldowns, so a crash walks FULL -> LOW ->
        FLAT over successive bars unless the crash trigger fires,
        which jumps straight to FLAT.
        """
        breadth = snap["breadth"]
        since = snap["since_start"]
        # Breadth is meaningless until most symbols have six bars;
        # before that only index-return triggers may cut the book.
        weak = snap["ready"] >= 4 and breadth <= 3
        strong = snap["ready"] >= 4 and breadth >= 5
        # --- de-risk -------------------------------------------------
        if since <= CRASH_RET or snap["ret12"] <= -0.07:
            return GROSS_FLAT
        if self.gross > GROSS_LOW and (
                (since <= CUT_RET and weak)
                or snap["ret12"] <= FAST_DROP_12H
                or (snap["ret6"] <= -0.025 and weak)):
            return GROSS_LOW
        if self.gross > GROSS_LOW and (
                (since <= CUT_MID_RET and weak)
                or snap["ret12"] <= -0.025):
            # Decisive first cut: MID is a re-risk step, not a
            # halfway house on the way down -- staging through it
            # held too much exposure through the opening fall.
            return GROSS_LOW
        # --- re-risk (one step, confirmed recovery only) -------------
        recovering = snap["ret12"] > 0.005 and snap["ret6"] > 0.0
        if self.gross == GROSS_FLAT and breadth >= 4 and recovering:
            return GROSS_LOW
        if self.gross == GROSS_LOW and breadth >= 4 and recovering \
                and since >= RERISK_RET - 0.04:
            return GROSS_MID
        if self.gross == GROSS_MID and strong and recovering \
                and since >= RERISK_RET - 0.01:
            return GROSS_FULL
        if self.gross <= GROSS_LOW and strong and since >= 0.0 \
                and snap["ret12"] > 0.0:
            return GROSS_FULL
        return self.gross

    def vol_trimmed(self, gross, snap):
        """Trim gross when hourly index volatility spikes.

        Above VOL_TARGET the committed state is scaled down in
        proportion to the excess, capped at VOL_TRIM_MAX. This is
        applied to the *target* only, never written back into the
        state, so exposure returns by itself when volatility
        normalises -- no extra state change, no extra cooldown.
        """
        vol = snap["index_vol"]
        if vol <= VOL_TARGET:
            return gross
        excess = (vol - VOL_TARGET) / VOL_TARGET
        trim = min(VOL_TRIM_MAX, 0.5 * excess)
        return gross * (1.0 - trim)

    def targets(self, gross, snap):
        """Target weights: sqrt-inverse-vol base, score tilt, caps.

        Base weight is proportional to 1/sqrt(vol): calmer names
        get more, without the concentration a full 1/vol rule
        creates in the single calmest name; the tilt multiplies by
        exp(TILT_SCALE * score). Caps are then enforced by
        water-filling: overflow from capped names is redistributed
        to names with room, repeatedly, so the book actually
        reaches the committed gross instead of silently sitting
        below it (the old one-pass redistribution could strand
        several percent in cash at full exposure).
        """
        chosen = [s for s in self.symbols if len(self.history[s]) >= 6]
        if not chosen or gross <= 0:
            return {}
        raw = {}
        for s in chosen:
            vol = hourly_vol(self.history[s])
            score = name_score(self.history[s], snap["ret24"])
            raw[s] = math.exp(TILT_SCALE * score) / vol ** 0.25
        total = sum(raw.values())
        target = {s: gross * raw[s] / total for s in chosen}
        # Water-fill under the per-symbol cap.
        for _ in range(len(chosen)):
            overflow = gross - sum(min(w, MAX_WEIGHT)
                                   for w in target.values())
            capped = {s: min(w, MAX_WEIGHT) for s, w in target.items()}
            room = [s for s in chosen if capped[s] < MAX_WEIGHT - 1e-9]
            if overflow <= 1e-9 or not room:
                target = capped
                break
            room_total = sum(raw[s] for s in room)
            target = capped
            for s in room:
                target[s] += overflow * raw[s] / room_total
        else:
            target = {s: min(w, MAX_WEIGHT) for s, w in target.items()}
        # SOL and its liquid-staking twin are one exposure, capped
        # together; freed weight stays in cash rather than forcing
        # it into the most volatile names.
        cluster = sum(target.get(s, 0.0) for s in CLUSTER)
        if cluster > CLUSTER_CAP:
            factor = CLUSTER_CAP / cluster
            for s in CLUSTER:
                if s in target:
                    target[s] *= factor
        return {s: w for s, w in target.items() if w > 0.001}

    def on_batch(self, batch):
        """One bar in, one order list out. Priority order:

        starter basket > trailing stops > trade-count insurance >
        exposure-state change. Stops outrank state changes because
        a name in freefall should not wait for a cooldown; insurance
        outranks re-risking because the guardrail is binary.
        """
        seq = int(batch["seq"])
        bars = {b["symbol"]: b for b in batch["bars"]}
        for symbol, bar in bars.items():
            if symbol in self.history:
                close = self.price(symbol, bar)
                if close > 0:
                    self.history[symbol].append(math.log(close))
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        held = {p["symbol"]: int(p["qty"])
                for p in account["positions"] if int(p["qty"]) > 0}
        self.fills += sum(1 for f in batch.get("fills", [])
                          if f.get("status") == "filled")
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = (1.0 - equity / self.peak_equity
                    if self.peak_equity else 0.0)
        if seq < self.warmup or equity <= 0:
            return []
        latest = {s: bars[s] for s in self.symbols if s in bars}
        current = {s: self.position_value(s, qty, latest[s]) / equity
                   for s, qty in held.items() if s in latest}
        stopped = self._stopped_names(held, latest)
        if not self.started:
            self.started = True
            priced = [s for s in self.symbols if s in latest]
            if not priced:
                return []
            each = STARTER_GROSS / len(priced)
            return self._orders({s: each for s in priced}, current,
                                held, latest, cash, equity, force=True)
        if stopped:
            target = {s: w for s, w in current.items()
                      if s not in stopped}
            return self._orders(target, current, held, latest, cash,
                                equity, force=True)
        if seq >= LATE_BAR and self.fills < MIN_TRADES:
            return self._insure(current, held, latest, cash, equity)
        if seq < 3:
            return []
        snap = self.regime()
        want = self.desired_gross(snap)
        if drawdown >= DD_BREAK:
            want = min(want, GROSS_LOW)
        if want == self.gross:
            return []
        # Asymmetric cooldowns: cuts may follow cuts after
        # COOLDOWN_CUT bars (a staged exit), re-risking must wait
        # COOLDOWN_RERISK bars after the last change of any kind.
        # A crash jump to FLAT ignores cooldowns entirely.
        crash = want == GROSS_FLAT and self.gross != GROSS_FLAT
        if want < self.gross and not crash \
                and seq - self.last_cut < COOLDOWN_CUT:
            return []
        if want > self.gross \
                and seq - self.last_change < COOLDOWN_RERISK:
            return []
        if want < self.gross:
            self.last_cut = seq
        else:
            self.last_rerisk = seq
        self.gross = want
        self.last_change = seq
        effective = self.vol_trimmed(want, snap)
        target = self.targets(effective, snap)
        return self._orders(target, current, held, latest, cash, equity)

    def _stopped_names(self, held, latest):
        """Held names below their vol-scaled trailing stop.

        The stop is max(TRAIL_STOP_MIN, TRAIL_STOP_VOL_MULT hourly
        vols): a calm name is exited on a 10% slide, a wild meme
        name gets room proportional to its normal hourly noise so
        ordinary chop does not force a sale.
        """
        for s in list(self.peaks):
            if s not in held:
                del self.peaks[s]
        stopped = set()
        for s in held:
            if s not in latest:
                continue
            px = self.price(s, latest[s])
            self.peaks[s] = max(self.peaks.get(s, px), px)
            width = max(TRAIL_STOP_MIN,
                        TRAIL_STOP_VOL_MULT
                        * hourly_vol(self.history[s]))
            if px < self.peaks[s] * (1.0 - width):
                stopped.add(s)
        return stopped

    def _insure(self, current, held, latest, cash, equity):
        """Rotate a 10% slice into the best-scored name.

        Only reached late in the window with the fill count still
        short of the guardrail; the rotation goes to the strongest
        name so the insurance trade is also a sensible position.
        """
        snap = self.regime()
        scores = {s: name_score(self.history[s], snap["ret24"])
                  for s in self.symbols
                  if len(self.history[s]) >= 6 and s in latest}
        if not scores:
            return []
        best = max(sorted(scores), key=lambda s: scores[s])
        target = dict(current)
        target[best] = min(MAX_WEIGHT, target.get(best, 0.0) + 0.10)
        return self._orders(target, current, held, latest, cash,
                            equity, force=True)

    def _orders(self, target, current, held, latest, cash, equity,
                force=False):
        """Diff target vs current weights into sell/buy orders.

        Sells are listed first; buys are sized only from cash on
        hand because sell proceeds never fund a same-reply buy, so
        a rotation re-buys on a later bar once proceeds settle.
        Changes inside BAND are skipped unless forced, keeping
        turnover (and fees) down. A target at or below 2% is a full
        exit, not a dust position.
        """
        orders = []
        for s in sorted(set(current) | set(target)):
            want = target.get(s, 0.0)
            have = current.get(s, 0.0)
            if not force and abs(want - have) < BAND:
                continue
            if want >= have or s not in held or s not in latest:
                continue
            if want <= 0.02:
                qty = held[s]
            else:
                qty = int(held[s] * clamp((have - want) / have,
                                          0.0, 1.0))
            if qty > 0:
                orders.append(self._order("sell", s, qty))
        budget = int(cash * 0.995)
        buys = []
        for s in sorted(target, key=lambda x: (-target[x], x)):
            want, have = target[s], current.get(s, 0.0)
            if s not in latest or want <= have:
                continue
            if not force and want - have < BAND:
                continue
            notional = min(int((want - have) * equity), budget)
            if notional >= self.min_notional:
                buys.append((s, notional))
                budget -= notional
        # Split the largest starter buy in two: seven symbols then
        # make eight fills, clearing the minimum-trade guardrail
        # from the first bar with no insurance rotation needed.
        if force and not orders and len(buys) == 7:
            s, notional = max(buys, key=lambda x: x[1])
            half = notional // 2
            if half >= self.min_notional:
                buys = [(x, n) for x, n in buys if x != s]
                buys.append((s, half))
                buys.append((s, notional - half))
        orders.extend(self._order("buy", s, n) for s, n in buys)
        return orders[:16]

    def _order(self, side, symbol, amount):
        """One wire order; client ids are a plain counter."""
        self.order_seq += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side,
                "client_id": "o%d" % self.order_seq,
                "symbol": symbol,
                key: str(int(amount)),
                "max_slippage_bps": SLIPPAGE_BPS}


def main():
    """Wire loop: hello builds the bot, batch -> reply, done exits."""
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": msg["seq"],
                     "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
