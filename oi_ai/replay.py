"""Reconstruct the racecards available at the simulated betting cutoff."""

from __future__ import annotations

from bisect import bisect_right

import pandas as pd

from .evaluation import DecisionPolicy, _horse_numbers, _number, _require_columns, _timestamp
from .ingest import CSV_FIELDS


_ROSTER_KEYS = {"race_id", "start_at", "venue", "horse_id", "horse_no", "status"}
_OUTCOMES = {"finish_position", "payout_yen", "final_odds", "refund_yen"}
_POST_RACE = _OUTCOMES | {
    "finish_time_seconds", "finish_popularity", "finish_margin", "last_3f_seconds", "settlement",
}
_CARD_FIELDS = tuple(column for column in CSV_FIELDS if column not in _POST_RACE)
_TIMESTAMPS = ("published_at", "observed_at")
_RESULT_FIELDS = ("finish_position", "payout_yen", "final_odds", "refund_yen")


def _captures(cards):
    times = {value: _timestamp(value) for value in cards["observed_at"].unique()}
    by_capture = {}
    for observed, packet in cards.groupby(cards["observed_at"].map(times), sort=False):
        published = {_timestamp(value) for value in packet["published_at"].unique()}
        by_capture[observed] = (next(iter(published)) if len(published) == 1 else None, packet)
    return sorted(by_capture), by_capture


def _race_stamp(rows):
    starts = {_timestamp(value) for value in rows["start_at"]}
    return next(iter(starts)) if len(starts) == 1 else None


def _race_roster(rows):
    numbers = _horse_numbers(rows["horse_no"])
    ids = rows["horse_id"].astype("string").str.strip()
    if numbers is None or ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        return None
    return dict(zip(numbers, ids))


def prepare_replay(official: pd.DataFrame, racecards: pd.DataFrame, *, race_ids: set, policy: DecisionPolicy) -> pd.DataFrame:
    """Join cutoff racecard inputs to later outcomes for verified replay races.

    Each capture time denotes one entire source packet. An empty packet may be
    represented by a timestamp-only row. Runtime can additionally abstain on
    field changes or stale data after the exact replay cutoff.
    """
    columns = [*_CARD_FIELDS, *_TIMESTAMPS, *_RESULT_FIELDS]
    if not race_ids or racecards.empty:
        return pd.DataFrame(columns=columns)
    _require_columns(official, _ROSTER_KEYS | {"finish_position", "payout_yen"})
    _require_columns(racecards, _ROSTER_KEYS | {"declared_field_size", *_TIMESTAMPS})
    times, by_capture = _captures(racecards)
    records = []

    for race_id, results in official.groupby("race_id", sort=False):
        if race_id not in race_ids:
            continue
        start = _race_stamp(results)
        venues = results["venue"].unique()
        if start is None or len(venues) != 1 or pd.isna(venues[0]):
            continue
        cutoff = start - pd.Timedelta(minutes=policy.cutoff_minutes)
        index = bisect_right(times, cutoff) - 1
        if index < 0:
            continue
        observed = times[index]
        published, packet = by_capture[observed]
        if published is None or published > observed or (cutoff - published).total_seconds() > policy.max_odds_age_seconds:
            continue
        card = packet.loc[packet["race_id"].eq(race_id).fillna(False)]
        declared_size = {_number(value) for value in card["declared_field_size"]}
        if declared_size != {len(card)} or card["status"].eq("active").sum() < 2:
            continue
        if _race_stamp(card) != start or not card["venue"].eq(venues[0]).fillna(False).all():
            continue
        card_roster = _race_roster(card)
        result_roster = _race_roster(results)
        if card_roster is None or card_roster != result_roster:
            continue
        if not card["status"].isin({"active", "scratched"}).all() or not results["status"].isin({"active", "scratched"}).all():
            continue

        result_by_horse = dict(zip(result_roster, results.to_dict("records")))
        race_records = []
        for horse_no, row in zip(card_roster, card.to_dict("records")):
            outcome = result_by_horse[horse_no]
            refund = None
            if row["status"] == "scratched" and outcome["status"] != "scratched":
                break
            if row["status"] == "active" and outcome["status"] == "scratched":
                refund = _number(outcome.get("refund_yen"))
                if refund is None:
                    refund = _number(outcome["payout_yen"])
                if refund != 100:
                    break
            race_records.append({
                **{column: row.get(column) for column in _CARD_FIELDS},
                "horse_no": horse_no,
                "published_at": published.isoformat(),
                "observed_at": observed.isoformat(),
                "finish_position": outcome["finish_position"],
                "payout_yen": outcome["payout_yen"],
                "final_odds": outcome.get("final_odds"),
                "refund_yen": refund,
            })
        if len(race_records) == len(card):
            records.extend(race_records)
    return pd.DataFrame.from_records(records, columns=columns)
