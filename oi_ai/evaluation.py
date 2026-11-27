"""Race-level probability scoring and point-in-time paper betting."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


JST = ZoneInfo("Asia/Tokyo")
STAKE_YEN = 100
ODDS_COLUMNS = {"race_id", "horse_no", "odds", "published_at", "observed_at"}


@dataclass(frozen=True)
class DecisionPolicy:
    min_expected_return: float = 1.10
    min_odds: float = 1.0
    max_odds: float = 100.0
    max_uncertainty: float = 0.60
    max_odds_age_seconds: int = 480
    cutoff_minutes: float = 5
    enabled: bool = True

    def __post_init__(self):
        if not (math.isfinite(self.min_expected_return) and self.min_expected_return > 0):
            raise ValueError("min_expected_return must be positive and finite")
        if not (1 <= self.min_odds <= self.max_odds and math.isfinite(self.max_odds)):
            raise ValueError("odds bounds must be finite and ordered, with a minimum of 1")
        if not 0 <= self.max_uncertainty <= 1:
            raise ValueError("max_uncertainty must lie in [0, 1]")
        if not (0 < self.max_odds_age_seconds < math.inf and 0 < self.cutoff_minutes < math.inf):
            raise ValueError("odds freshness and cutoff must be positive and finite")


def _timestamp(value):
    if not isinstance(value, (str, datetime, pd.Timestamp)):
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (ValueError, OverflowError):
        return None
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        return None
    return timestamp


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _horse_numbers(series):
    values = [_number(value) for value in series]
    if any(value is None or value < 1 or not value.is_integer() for value in values):
        return None
    numbers = [int(value) for value in values]
    return numbers if len(set(numbers)) == len(numbers) else None


def _probabilities(series):
    values = [_number(value) for value in series]
    if not values or any(value is None or not 0 <= value <= 1 for value in values):
        return None
    return values if math.isclose(sum(values), 1, rel_tol=0, abs_tol=1e-6) else None


def _require_columns(frame, columns):
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")


def prediction_metrics(frame: pd.DataFrame, probability_col: str = "probability") -> dict:
    """Score completed races.

    Log loss, Brier, and calibration divide the positive target evenly
    across tied winners.
    """
    _require_columns(frame, {"race_id", "horse_no", "status", "finish_position", probability_col})
    log_losses = []
    brier_scores = []
    calibration_counts = [0] * 10
    calibration_predictions = [0.0] * 10
    calibration_outcomes = [0.0] * 10
    n_runners = n_top1 = n_excluded = 0

    for _, runners in frame.groupby("race_id", sort=False, dropna=False):
        active = runners[runners["status"].eq("active")]
        probabilities = _probabilities(active[probability_col])
        numbers = _horse_numbers(active["horse_no"])
        winners = np.array([_number(position) == 1 for position in active["finish_position"]])
        if (
            probabilities is None or numbers is None or not winners.any()
            or not runners["status"].isin({"active", "scratched"}).all()
        ):
            n_excluded += 1
            continue

        scores = np.array(probabilities)
        targets = winners / winners.sum()
        top = min(range(len(numbers)), key=lambda index: (-scores[index], numbers[index]))
        n_top1 += int(winners[top])
        n_runners += len(scores)
        log_losses.append(float(-np.log(np.clip(scores[winners], 1e-15, 1)).mean()))
        brier_scores.append(float(np.square(scores - targets).sum()))

        for score, target in zip(probabilities, targets):
            index = min(int(score * 10), 9)
            calibration_counts[index] += 1
            calibration_predictions[index] += score
            calibration_outcomes[index] += float(target)

    calibration = [
        {
            "lower": index / 10,
            "upper": (index + 1) / 10,
            "n_runners": count,
            "mean_probability": calibration_predictions[index] / count if count else None,
            "observed_win_rate": calibration_outcomes[index] / count if count else None,
        }
        for index, count in enumerate(calibration_counts)
    ]
    n_races = len(log_losses)
    calibration_error = sum(
        abs(prediction - outcome)
        for prediction, outcome in zip(calibration_predictions, calibration_outcomes)
    )
    return {
        "n_races": n_races,
        "n_runners": n_runners,
        "n_excluded_races": n_excluded,
        "n_top1": n_top1,
        "top1_accuracy": n_top1 / n_races if n_races else None,
        "log_loss": sum(log_losses) / n_races if n_races else None,
        "brier_score": sum(brier_scores) / n_races if n_races else None,
        "calibration_ece": calibration_error / n_runners if n_runners else None,
        "calibration": calibration,
    }


def _odds_captures(odds):
    if odds is None or odds.empty or not ODDS_COLUMNS.issubset(odds.columns):
        return [], {}
    times = {value: _timestamp(value) for value in odds["observed_at"].unique()}
    by_capture = {}
    for received, rows in odds.groupby(odds["observed_at"].map(times), sort=False):
        published = {_timestamp(value) for value in rows["published_at"].unique()}
        by_capture[received] = (published.pop() if len(published) == 1 else None, rows)
    return sorted(by_capture), by_capture


def _snapshot(captures, race_id, as_of, policy):
    times, by_capture = captures
    index = bisect_right(times, as_of) - 1
    if index < 0:
        return None

    observed = times[index]
    published, latest = by_capture[observed]
    if published is None or published > observed:
        return None
    if (as_of - published).total_seconds() > policy.max_odds_age_seconds:
        return None
    race_quotes = latest[latest["race_id"].astype("string").eq(race_id).fillna(False)]
    if race_quotes.empty:
        return None
    return race_quotes, published.isoformat(), observed.isoformat()


def _quote_prices(numbers, quotes):
    quoted_numbers = _horse_numbers(quotes["horse_no"])
    if numbers is None or quoted_numbers is None or set(numbers) != set(quoted_numbers):
        return None
    prices = {number: _number(odd) for number, odd in zip(quoted_numbers, quotes["odds"])}
    return prices if prices and all(price is not None and price >= 1 for price in prices.values()) else None


def _candidate(active, numbers, prices, race_id, published, observed, policy):
    probabilities = _probabilities(active["probability"])
    if probabilities is None or prices is None or not policy.enabled:
        return None

    candidates = []
    for number, probability, raw_uncertainty in zip(numbers, probabilities, active["uncertainty"]):
        odd = prices[number]
        uncertainty = _number(raw_uncertainty)
        expected_return = probability * odd
        if uncertainty is None or not 0 <= uncertainty <= policy.max_uncertainty:
            continue
        if not policy.min_odds <= odd <= policy.max_odds or expected_return < policy.min_expected_return:
            continue
        candidates.append({
            "race_id": race_id,
            "horse_no": number,
            "probability": probability,
            "uncertainty": uncertainty,
            "odds": odd,
            "expected_return": expected_return,
            "published_at": published,
            "observed_at": observed,
        })
    return min(candidates, key=lambda row: (-row["expected_return"], -row["probability"], row["horse_no"])) if candidates else None


def select_candidate(runners: pd.DataFrame, odds: pd.DataFrame, *, as_of, policy: DecisionPolicy) -> dict | None:
    """Select at most one horse from the complete race snapshot known at as_of."""
    if not policy.enabled or runners.empty:
        return None
    _require_columns(runners, {"race_id", "horse_no", "status", "probability", "uncertainty"})
    race_ids = runners["race_id"].dropna().astype(str).unique()
    if len(race_ids) != 1 or runners["race_id"].isna().any():
        return None
    now = _timestamp(as_of)
    if (
        now is None or not runners["status"].isin({"active", "scratched"}).all()
        or _horse_numbers(runners["horse_no"]) is None
    ):
        return None
    if "start_at" in runners:
        starts = {_timestamp(value) for value in runners["start_at"]}
        if len(starts) != 1 or None in starts or now >= next(iter(starts)):
            return None

    active = runners[runners["status"].eq("active")]
    race_id = str(race_ids[0])
    snapshot = _snapshot(_odds_captures(odds), race_id, now, policy)
    if snapshot is None:
        return None
    quotes, published, observed = snapshot
    numbers = _horse_numbers(active["horse_no"])
    prices = _quote_prices(numbers, quotes)
    return _candidate(active, numbers, prices, race_id, published, observed, policy)


def _settlement(runners, horse_no):
    row = runners[pd.to_numeric(runners["horse_no"], errors="coerce").eq(horse_no)].iloc[0]
    refund = _number(row.get("refund_yen"))
    payout = _number(row.get("payout_yen"))
    if str(row.get("settlement")) == "refund":
        refund = payout
    if refund is not None and refund > 0 and refund.is_integer():
        return int(refund), False, True

    winners = runners["status"].eq("active") & pd.to_numeric(runners["finish_position"], errors="coerce").eq(1)
    winning_payouts = [_number(value) for value in runners.loc[winners, "payout_yen"]]
    if not winning_payouts or any(value is None or value < 100 or not value.is_integer() for value in winning_payouts):
        return None, None, None
    position = _number(row.get("finish_position"))
    if position == 1:
        return int(payout), True, False
    if payout in (None, 0):
        return 0, False, False
    return None, None, None


def _financial_metrics(bets):
    settled = [bet for bet in bets if bet["payout_yen"] is not None]
    stake = STAKE_YEN * len(settled)
    payout = sum(bet["payout_yen"] for bet in settled)
    equity = peak = drawdown = losses = losing_streak = 0
    for bet in settled:
        equity += bet["payout_yen"] - STAKE_YEN
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        if bet["won"]:
            losses = 0
        elif not bet["refunded"]:
            losses += 1
            losing_streak = max(losing_streak, losses)

    n_refunded = sum(bet["refunded"] for bet in settled)
    n_wins = sum(bet["won"] for bet in settled)
    n_graded = len(settled) - n_refunded
    return {
        "n_bets": len(settled),
        "n_candidates": len(bets),
        "n_unsettled": len(bets) - len(settled),
        "n_refunded": n_refunded,
        "n_wins": n_wins,
        "n_settled_days": len({bet["date"] for bet in settled}),
        "hit_rate": n_wins / n_graded if n_graded else None,
        "stake_yen": stake,
        "payout_yen": payout,
        "profit_yen": payout - stake,
        "roi": payout / stake if stake else None,
        "max_drawdown_yen": drawdown,
        "max_losing_streak": losing_streak,
    }


def _band(value, bounds):
    for lower, upper in zip(bounds, bounds[1:]):
        if lower <= value < upper:
            return f"{lower:g}–<{upper:g}" if math.isfinite(upper) else f"{lower:g}+"
    return f"<{bounds[0]:g}"


def _roi_interval(bets, race_days):
    by_day = defaultdict(lambda: [0, 0])
    for bet in bets:
        if bet["payout_yen"] is not None:
            by_day[bet["date"]][0] += bet["payout_yen"]
            by_day[bet["date"]][1] += STAKE_YEN
    if len(by_day) < 5 or sum(stake for _, stake in by_day.values()) < 20 * STAKE_YEN:
        return None

    day_totals = np.array([by_day[day] for day in sorted(race_days)])
    rng = np.random.default_rng(20261128)
    samples = []
    for _ in range(1000):
        indices = rng.integers(len(day_totals), size=len(day_totals))
        payout, stake = day_totals[indices].sum(axis=0)
        if stake:
            samples.append(float(payout / stake))
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "method": "meeting_day_bootstrap",
        "confidence": 0.95,
        "lower": float(lower),
        "upper": float(upper),
        "resamples": len(samples),
        "n_bet_days": sum(stake > 0 for _, stake in by_day.values()),
    }


def backtest(frame: pd.DataFrame, odds: pd.DataFrame | None = None, *, policy: DecisionPolicy, mode: str = "snapshots") -> dict:
    """Replay the simulated decision cutoff and settle only with official amounts."""
    if mode not in {"snapshots", "final_odds"}:
        raise ValueError("mode must be snapshots or final_odds")
    if mode == "snapshots" and odds is not None and not odds.empty:
        _require_columns(odds, ODDS_COLUMNS)
    captures = _odds_captures(odds if mode == "snapshots" else None)
    return _backtest(frame, captures, policy=policy, mode=mode)


def _backtest(frame, captures, *, policy, mode):
    required = {"race_id", "start_at", "venue", "horse_no", "status", "probability", "uncertainty", "finish_position", "payout_yen"}
    if mode == "final_odds":
        required.add("final_odds")
    _require_columns(frame, required)

    bets = []
    race_days = set()
    n_races = n_invalid_races = n_snapshot_races = 0
    for race_id, runners in frame.groupby("race_id", sort=False, dropna=False):
        starts = {_timestamp(value) for value in runners["start_at"]}
        venues = runners["venue"].dropna().unique()
        if (
            pd.isna(race_id) or len(starts) != 1 or None in starts or len(venues) != 1
            or runners["venue"].isna().any()
            or not runners["status"].isin({"active", "scratched"}).all()
            or _horse_numbers(runners["horse_no"]) is None
        ):
            n_invalid_races += 1
            continue
        start = starts.pop()
        day = start.tz_convert(JST).date().isoformat()
        cutoff = start - pd.Timedelta(minutes=policy.cutoff_minutes)
        n_races += 1
        race_days.add(day)
        active = runners[runners["status"].eq("active")]
        numbers = _horse_numbers(active["horse_no"])
        published = observed = None
        if mode == "snapshots":
            snapshot = _snapshot(captures, str(race_id), cutoff, policy)
            if snapshot is None:
                continue
            quotes, published, observed = snapshot
        else:
            quotes = active[["horse_no", "final_odds"]].rename(columns={"final_odds": "odds"})

        prices = _quote_prices(numbers, quotes)
        if mode == "snapshots" and prices is not None:
            n_snapshot_races += 1
        pick = _candidate(active, numbers, prices, str(race_id), published, observed, policy)
        if pick is None:
            continue

        payout, won, refunded = _settlement(runners, pick["horse_no"])
        bets.append({
            **pick,
            "venue": str(venues[0]),
            "start_at": start.isoformat(),
            "decision_at": cutoff.isoformat() if mode == "snapshots" else None,
            "date": day,
            "stake_yen": STAKE_YEN,
            "payout_yen": payout,
            "won": won,
            "refunded": refunded,
        })

    bets.sort(key=lambda bet: (pd.Timestamp(bet["start_at"]), bet["race_id"]))
    strata = {
        "month": defaultdict(list),
        "year": defaultdict(list),
        "venue": defaultdict(list),
        "odds": defaultdict(list),
        "expected_return": defaultdict(list),
    }
    for bet in bets:
        strata["month"][bet["date"][:7]].append(bet)
        strata["year"][bet["date"][:4]].append(bet)
        strata["venue"][bet["venue"]].append(bet)
        strata["odds"][_band(bet["odds"], (1, 2, 5, 10, 20, math.inf))].append(bet)
        strata["expected_return"][_band(bet["expected_return"], (1, 1.05, 1.10, 1.20, 1.50, math.inf))].append(bet)

    return {
        "mode": mode,
        "uses_pre_cutoff_odds": mode == "snapshots",
        "metrics": {
            **_financial_metrics(bets),
            "n_races": n_races,
            "n_invalid_races": n_invalid_races,
            "n_snapshot_races": n_snapshot_races if mode == "snapshots" else None,
            "race_coverage": len(bets) / n_races if n_races else None,
        },
        "strata": {
            dimension: {label: _financial_metrics(group) for label, group in groups.items()}
            for dimension, groups in strata.items()
        },
        "roi_interval": _roi_interval(bets, race_days),
        "bets": bets,
    }


def choose_policy(tuning_frame: pd.DataFrame, odds: pd.DataFrame | None, *, policies=None, min_bets: int = 20) -> DecisionPolicy:
    """Choose by snapshot ROI on tuning races. Disable betting without evidence."""
    if min_bets < 1:
        raise ValueError("min_bets must be positive")
    best_policy = replace(DecisionPolicy(), enabled=False)
    if odds is None or odds.empty:
        return best_policy
    _require_columns(odds, ODDS_COLUMNS)
    captures = _odds_captures(odds)
    if policies is None:
        policies = [
            DecisionPolicy(min_expected_return=expected, min_odds=minimum, max_odds=maximum)
            for expected in (1.05, 1.10, 1.15)
            for minimum, maximum in ((1.0, 15.0), (1.0, 30.0), (2.0, 30.0))
        ]

    best_score = (1.0, 0)
    for candidate in policies:
        metrics = _backtest(tuning_frame, captures, policy=candidate, mode="snapshots")["metrics"]
        count = metrics["n_bets"] - metrics["n_refunded"]
        roi = metrics["roi"]
        if count >= min_bets and roi is not None and roi > 1 and (roi, count) > best_score:
            best_score = (roi, count)
            best_policy = candidate
    return best_policy
