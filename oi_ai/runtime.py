"""Archive NAR daily packets and run the Oi paper-only workflow."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
import zipfile
import zlib
from contextlib import closing
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from monitor import ODDS_URL, RACE_URL, TZ, http_get
from oi_ai.evaluation import DecisionPolicy, select_candidate
from oi_ai.features import build_features, read_runners
from oi_ai.ingest import CSV_FIELDS, VOID_RACE_MARKERS, parse_odds_zip, parse_race_zip
from oi_ai.model import load_model

SOURCE_PATTERN = re.compile(r"(?<!\d)(\d{8})_(\d{10})_(race|odds)\.zip\b", re.IGNORECASE)
WEBHOOK_PATTERN = re.compile(r"https://discord\.com/api/webhooks/\d+/[A-Za-z0-9_-]+")
MIN_NETWORK_INTERVAL = timedelta(minutes=2)
MIN_START_BUFFER = timedelta(minutes=1)
ODDS_COLUMNS = ["race_id", "horse_no", "odds", "published_at", "observed_at"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS captures (
    source TEXT NOT NULL CHECK (source IN ('race', 'odds')),
    published_at TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    payload BLOB NOT NULL,
    live INTEGER NOT NULL CHECK (live IN (0, 1)),
    PRIMARY KEY (source, published_at, observed_at)
);
CREATE INDEX IF NOT EXISTS captures_latest ON captures (source, observed_at, published_at);
CREATE TABLE IF NOT EXISTS capture_quota (
    source TEXT PRIMARY KEY,
    attempt_at TEXT NOT NULL,
    next_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('fetching', 'ok', 'error'))
);
CREATE TABLE IF NOT EXISTS paper_picks (
    race_id TEXT PRIMARY KEY,
    start_at TEXT NOT NULL,
    horse_no INTEGER NOT NULL,
    decision_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    payout_yen INTEGER CHECK (payout_yen >= 0),
    settled_at TEXT,
    result TEXT,
    notification_state TEXT NOT NULL
        CHECK (notification_state IN ('preview_only', 'pending', 'sending', 'sent', 'uncertain', 'expired'))
);
"""


def now_utc():
    return datetime.now(timezone.utc)


def timestamp(value):
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(parsed, datetime) or parsed.utcoffset() is None:
        raise ValueError("日時にタイムゾーンを指定してください（例 +09:00）")
    return parsed.astimezone(timezone.utc)


def timestamp_text(value):
    return timestamp(value).isoformat(timespec="microseconds")


def open_database(path):
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(SCHEMA)
    return connection


def reserve_capture(connection, source, observed_at):
    """Reserve the daily endpoint before a network call, even on failure."""
    cutoff = timestamp_text(observed_at + MIN_NETWORK_INTERVAL)
    attempt_at = timestamp_text(observed_at)
    with connection:
        result = connection.execute(
            """
            INSERT INTO capture_quota VALUES (?, ?, ?, 'fetching')
            ON CONFLICT(source) DO UPDATE SET attempt_at=excluded.attempt_at,
            next_at=excluded.next_at, state='fetching'
            WHERE capture_quota.next_at <= ?
            """,
            (source, attempt_at, cutoff, attempt_at),
        )
    return result.rowcount == 1


def source_time(filename, source, observed_at):
    filenames = {
        (date, epoch) for date, epoch, kind in SOURCE_PATTERN.findall(filename)
        if kind.lower() == source
    }
    if len(filenames) != 1:
        raise ValueError(f"{source} ZIPの配信日時をファイル名から確認できません")
    date, epoch = filenames.pop()
    published_at = datetime.fromtimestamp(int(epoch), timezone.utc)
    observed_at = timestamp(observed_at)
    if published_at > observed_at:
        raise ValueError(f"{source} ZIPの配信日時が取得日時より後です")
    if date != observed_at.astimezone(TZ).strftime("%Y%m%d"):
        raise ValueError(f"{source} ZIPが取得日のデータではありません")
    if date != published_at.astimezone(TZ).strftime("%Y%m%d"):
        raise ValueError(f"{source} ZIPのファイル名と配信日が一致しません")
    return published_at


def store_capture(connection, source, published_at, observed_at, rows, *, live=False):
    published_at, observed_at = map(timestamp_text, (published_at, observed_at))
    if published_at > observed_at:
        raise ValueError("配信日時が取得日時より後です")
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload = zlib.compress(encoded.encode("utf-8"))
    inserted = connection.execute(
        "INSERT OR IGNORE INTO captures VALUES (?, ?, ?, ?, ?)",
        (source, published_at, observed_at, payload, int(live)),
    )
    if inserted.rowcount:
        return
    existing = connection.execute(
        "SELECT payload, live FROM captures WHERE source=? AND published_at=? AND observed_at=?",
        (source, published_at, observed_at),
    ).fetchone()
    if (existing is None or zlib.decompress(existing["payload"]) != encoded.encode("utf-8")
            or existing["live"] != int(live)):
        raise ValueError("同じ配信・取得時刻に異なる内容があるため取り込みを停止しました")


def capture_once(connection, *, live=False, race_zip=None, odds_zip=None, observed_at=None, clock=now_utc):
    if live:
        if any(item is not None for item in (race_zip, odds_zip, observed_at)):
            raise ValueError("--live とローカルZIP・取得日時の指定は併用できません")
        sources = [("race", RACE_URL), ("odds", ODDS_URL)]
    else:
        if any(item is None for item in (race_zip, odds_zip, observed_at)):
            raise ValueError("ローカル取り込みには両ZIPと --observed-at が必要です")
        sources = [("race", race_zip), ("odds", odds_zip)]
        observed_at = timestamp(observed_at)

    captured = []
    for source, location in sources:
        attempt_at = timestamp(clock()) if live else None
        if live and not reserve_capture(connection, source, attempt_at):
            continue
        try:
            if live:
                packet, filename = http_get(location)
                received_at = timestamp(clock())
            else:
                packet, filename = Path(location).read_bytes(), Path(location).name
                received_at = observed_at
            published_at = source_time(filename, source, received_at)
            rows = (parse_race_zip(packet, completed_only=False) if source == "race"
                    else parse_odds_zip(packet))
            captured.append((source, published_at, received_at, rows))
            if live:
                with connection:
                    store_capture(connection, *captured[-1], live=True)
                    set_capture_state(connection, source, attempt_at, "ok")
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, sqlite3.Error):
            if live:
                with connection:
                    set_capture_state(connection, source, attempt_at, "error")
            raise
    if not live:
        with connection:
            for capture in captured:
                store_capture(connection, *capture)
    return {
        "status": "captured" if captured else "rate_limited",
        "sources": {
            source: {
                "rows": len(rows),
                "published_at": timestamp_text(published_at),
                "observed_at": timestamp_text(received_at),
            }
            for source, published_at, received_at, rows in captured
        },
    }


def set_capture_state(connection, source, attempt_at, state):
    connection.execute(
        "UPDATE capture_quota SET state=? WHERE source=? AND attempt_at=?",
        (state, source, timestamp_text(attempt_at)),
    )


def healthy_sources(connection):
    states = connection.execute("SELECT state FROM capture_quota WHERE source IN ('race', 'odds')").fetchall()
    return len(states) == 2 and all(row["state"] == "ok" for row in states)


def latest_capture(connection, source, as_of):
    return connection.execute(
        """
        SELECT * FROM captures WHERE source=? AND observed_at<=?
        ORDER BY observed_at DESC, published_at DESC LIMIT 1
        """,
        (source, timestamp_text(as_of)),
    ).fetchone()


def capture_rows(capture):
    return json.loads(zlib.decompress(capture["payload"]))


def odds_frame(captures):
    rows = []
    for capture in captures:
        quotes = capture_rows(capture) or [{}]
        rows.extend({
            **quote, "published_at": capture["published_at"], "observed_at": capture["observed_at"],
        } for quote in quotes)
    return pd.DataFrame.from_records(rows, columns=ODDS_COLUMNS)


def export_odds(connection, destination):
    return export_captures(connection, destination, source="odds", fieldnames=ODDS_COLUMNS)


def export_cards(connection, destination):
    fields = [*CSV_FIELDS, "published_at", "observed_at"]
    return export_captures(connection, destination, source="race", fieldnames=fields)


def export_captures(connection, destination, *, source, fieldnames):
    captures = connection.execute(
        "SELECT * FROM captures WHERE source=? ORDER BY observed_at, published_at", (source,),
    )
    target = Path(destination)
    count = 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                            prefix=f".{target.name}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=[*fieldnames, "live"])
            writer.writeheader()
            for capture in captures:
                provenance = {field: capture[field] for field in ("published_at", "observed_at", "live")}
                rows = capture_rows(capture) or [{}]
                writer.writerows({**row, **provenance} for row in rows)
                count += len(rows)
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return count


def race_frame(capture, as_of, *, max_age_seconds=None):
    if capture is None:
        return pd.DataFrame()
    earliest = as_of - timedelta(seconds=max_age_seconds) if max_age_seconds is not None else None
    if earliest is not None and timestamp(capture["published_at"]) < earliest:
        return pd.DataFrame()
    frame = pd.DataFrame.from_records(capture_rows(capture))
    if frame.empty:
        return frame
    frame["start_at"] = frame["start_at"].map(timestamp)
    return frame.loc[frame["start_at"].map(lambda start: start.astimezone(TZ).date())
                     == as_of.astimezone(TZ).date()]


def valid_roster(entries, *, require_declared=False):
    if entries.empty or entries["start_at"].nunique() != 1:
        return False
    if not entries["status"].isin(["active", "scratched"]).all():
        return False
    if entries["finish_position"].notna().any():
        return False
    if "settlement" in entries and entries["settlement"].eq("refund").all():
        return False
    active = int(entries["status"].eq("active").sum())
    declared = entries.get("declared_field_size", pd.Series(dtype=float)).dropna().unique()
    complete = (len(declared) == 1 and declared[0] == len(entries)) or (not require_declared and not len(declared))
    return active >= 2 and complete


def field_matches(current, earlier):
    columns = [
        column for column in (
            "horse_no", "horse_id", "status", "start_at", "venue", "class_name", "surface", "going",
            "sex", "distance_m", "gate", "age", "jockey_id", "trainer_id", "weight_kg", "body_weight_kg",
            "body_weight_change_kg", "weather", "course_direction", "career_form", "venue_form",
            "distance_form", "jockey_form",
        ) if column in current.columns or column in earlier.columns
    ]
    current_field = current.reindex(columns=columns).sort_values("horse_no").reset_index(drop=True)
    earlier_field = earlier.reindex(columns=columns).sort_values("horse_no").reset_index(drop=True)
    return current_field.equals(earlier_field)


def preview_message(pick, runner, start_at, decision_at, *, research):
    start = timestamp(start_at).astimezone(TZ)
    observed = timestamp(pick["observed_at"]).astimezone(TZ)
    published = timestamp(pick["published_at"]).astimezone(TZ)
    decision = timestamp(decision_at).astimezone(TZ)
    race_no = str(pick["race_id"]).rsplit("-", 1)[-1].lstrip("0")
    race_name = runner.get("race_name") or ""
    candidate = "研究用の仮想購入候補" if research else "仮想購入候補"
    rule = "暫定の研究条件" if research else "検証済みの条件"
    return (
        f"🏇 {start:%Y-%m-%d} 大井 {race_no}R {race_name}｜{start:%H:%M}発走\n"
        f"{candidate} 単勝 100円｜{pick['horse_no']}番 {runner.get('horse_name', '')}\n"
        f"推定勝率 {pick['probability']:.1%} / 評価指数 {runner['score']:.1f}点\n"
        f"単勝 {pick['odds']:.1f}倍 / 期待払戻倍率 {pick['expected_return']:.2f}倍\n"
        f"オッズ配信 {published:%H:%M:%S}、取得 {observed:%H:%M:%S}、判定 {decision:%H:%M:%S}（JST）\n"
        f"候補理由 推定勝率×単勝オッズが{rule}を満たしました。\n"
        f"不安要素 モデル不確実性 {pick['uncertainty']:.0%}。オッズは締切まで変動します。"
    )


def record_pick(connection, pick, current_quote, runner, start_at, decision_at, *, research, expires_at, policy, notify):
    result = {**pick, "score": float(runner["score"]), "horse_name": str(runner.get("horse_name", "")),
              "horse_id": str(runner["horse_id"])}
    result["research_policy"] = research
    result["current_quote"] = current_quote
    result["policy"] = asdict(policy)
    result["decision_at"] = timestamp_text(decision_at)
    result["expires_at"] = timestamp_text(expires_at)
    result["discord_preview"] = preview_message(current_quote, runner, start_at, decision_at, research=research)
    with connection:
        inserted = connection.execute(
            """
            INSERT OR IGNORE INTO paper_picks (race_id, start_at, horse_no, decision_at, payload, notification_state)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (str(pick["race_id"]), timestamp_text(start_at), int(pick["horse_no"]),
             timestamp_text(decision_at), json.dumps(result, ensure_ascii=False, allow_nan=False),
             "pending" if notify else "preview_only"),
        )
    return result if inserted.rowcount else None


def predict_once(connection, model, history, *, as_of, policy=None, research=False, holdout_through=None, clock=None):
    as_of = timestamp(as_of)
    race_day = as_of.astimezone(TZ).date()
    if race_day <= date.fromisoformat(model.trained_through):
        return {"status": "model_from_later_period", "races": [], "paper_picks": []}
    max_age_seconds = policy.max_odds_age_seconds if policy else 480
    current_capture = latest_capture(connection, "race", as_of)
    entries = race_frame(current_capture, as_of, max_age_seconds=max_age_seconds)
    if entries.empty:
        return {"status": "no_fresh_entries", "races": [], "paper_picks": []}

    upcoming = entries.loc[entries["start_at"] > as_of]
    rosters = {race_id: roster for race_id, roster in upcoming.groupby("race_id", sort=False)
               if valid_roster(roster, require_declared=bool(current_capture["live"]))}
    if not rosters:
        return {"status": "no_upcoming_entries", "races": [], "paper_picks": []}
    # Prepare the feature history once for the set of upcoming races.
    predicted_all = model.predict(build_features(pd.concat(rosters.values(), ignore_index=True), history))
    sources_healthy = healthy_sources(connection) if clock and current_capture["live"] else True
    select = (policy is not None and policy.enabled and sources_healthy
              and (holdout_through is None or race_day > holdout_through))
    previews, picks = [], []
    for race_id, predicted in predicted_all.groupby("race_id", sort=False):
        current = rosters[race_id]
        start_at = current["start_at"].iloc[0]
        previews.append({
            "race_id": str(race_id),
            "start_at": timestamp_text(start_at),
            "runners": predicted[["horse_no", "horse_name", "probability", "rank", "score", "uncertainty"]]
            .sort_values("rank").to_dict(orient="records"),
        })
        if not select:
            continue
        decision_at = start_at - timedelta(minutes=policy.cutoff_minutes)
        if not decision_at <= as_of < start_at - MIN_START_BUFFER:
            continue

        decision_capture = latest_capture(connection, "race", decision_at)
        at_decision = race_frame(decision_capture, decision_at, max_age_seconds=max_age_seconds)
        if at_decision.empty:
            continue
        earlier = at_decision.loc[at_decision["race_id"] == race_id]
        if not valid_roster(earlier, require_declared=bool(decision_capture["live"])) or not field_matches(current, earlier):
            continue
        selected_snapshot = latest_capture(connection, "odds", decision_at)
        if selected_snapshot is None:
            continue
        if timestamp(selected_snapshot["published_at"]) < as_of - timedelta(seconds=max_age_seconds):
            continue
        quotes = odds_frame([selected_snapshot])
        # Keep scratches in the decision roster while the model evaluates active runners.
        decision_roster = earlier.merge(
            predicted[["horse_no", "probability", "uncertainty"]],
            on="horse_no", how="left", validate="one_to_one",
        )
        pick = select_candidate(decision_roster, quotes, as_of=decision_at, policy=policy)
        if pick is None:
            continue
        finished_at = timestamp(clock()) if clock else as_of
        expires_at = min(start_at - MIN_START_BUFFER,
                         timestamp(pick["published_at"]) + timedelta(seconds=max_age_seconds))
        if finished_at >= expires_at:
            continue
        refreshed_capture = latest_capture(connection, "race", finished_at)
        refreshed = race_frame(refreshed_capture, finished_at, max_age_seconds=max_age_seconds)
        if refreshed.empty or not field_matches(current, refreshed.loc[refreshed["race_id"] == race_id]):
            continue
        latest_quote = latest_capture(connection, "odds", finished_at)
        current_quote = select_candidate(decision_roster, odds_frame([latest_quote]), as_of=finished_at, policy=policy)
        if current_quote is None or current_quote["horse_no"] != pick["horse_no"]:
            continue
        runner = predicted.loc[predicted["horse_no"] == pick["horse_no"]].iloc[0]
        notify = (not research and bool(clock) and current_capture["live"] and decision_capture["live"]
                  and refreshed_capture["live"] and selected_snapshot["live"] and latest_quote["live"]
                  and healthy_sources(connection))
        recorded = record_pick(connection, pick, current_quote, runner, start_at, decision_at, research=research,
                               expires_at=expires_at, policy=policy, notify=notify)
        if recorded is not None:
            picks.append(recorded)
    return {"status": "ok", "races": previews, "paper_picks": picks}


def official_result(race, horse_no):
    """Return the official result and payout. Pending stays None."""
    selected = race.loc[race["horse_no"] == horse_no]
    if len(selected) != 1 or race["horse_no"].duplicated().any():
        return None
    if race["status"].isin(["void", "cancelled"]).all():
        return {"finish_position": None, "winners": [], "payout_yen": 100, "outcome": "refund"}
    if not race["status"].isin(["active", "scratched"]).all():
        return None
    positions = pd.to_numeric(race["finish_position"], errors="coerce")
    if (positions.dropna().lt(1) | positions.dropna().mod(1).ne(0)).any():
        return None
    payouts = pd.to_numeric(race["payout_yen"], errors="coerce")
    active = race.loc[race["status"].eq("active")]
    if (positions.isna().all() and payouts.eq(100).all() and not active.empty
            and "settlement" in race and race["settlement"].eq("refund").all()
            and "finish_margin" in active and active["finish_margin"].isin(VOID_RACE_MARKERS).all()):
        return {"finish_position": None, "winners": [], "payout_yen": 100, "outcome": "refund"}
    winners = (race["status"] == "active") & positions.eq(1)
    if not winners.any() or not payouts.loc[winners].map(
        lambda payout: pd.notna(payout) and float(payout).is_integer() and payout >= 100
    ).all():
        return None
    if (payouts.loc[(race["status"] == "active") & ~winners].fillna(0) > 0).any():
        return None
    index = selected.index[0]
    result = {
        "finish_position": int(positions.loc[index]) if pd.notna(positions.loc[index]) else None,
        "winners": [{"horse_no": int(race.at[i, "horse_no"]), "payout_yen": int(payouts.at[i])}
                    for i in race.index[winners]],
    }
    if selected.iloc[0]["status"] == "scratched":
        return {**result, "payout_yen": 100, "outcome": "refund"}
    if winners.loc[index]:
        return {**result, "payout_yen": int(payouts.loc[index]), "outcome": "win"}
    return {**result, "payout_yen": 0, "outcome": "loss"}


def settle_results(connection, results, *, as_of):
    if results.empty:
        return 0
    required = {"race_id", "horse_no", "horse_id", "start_at", "status", "finish_position", "payout_yen"}
    if not required.issubset(results.columns):
        raise ValueError(f"結果CSVの必須列が不足しています: {sorted(required - set(results.columns))}")
    as_of = timestamp(as_of)
    results = results.copy().reset_index(drop=True)
    results["horse_no"] = pd.to_numeric(results["horse_no"], errors="raise")
    results["start_at"] = results["start_at"].map(timestamp)
    groups = {str(race_id): race for race_id, race in results.groupby("race_id", sort=False)}
    settled = 0
    with connection:
        picks = connection.execute(
            "SELECT race_id, horse_no, payload FROM paper_picks WHERE payout_yen IS NULL AND start_at < ?",
            (timestamp_text(as_of),),
        ).fetchall()
        for pick in picks:
            race = groups.get(pick["race_id"])
            if race is None or race["start_at"].nunique() != 1 or race["start_at"].iloc[0] >= as_of:
                continue
            horse_id = json.loads(pick["payload"]).get("horse_id")
            selected = race.loc[race["horse_no"].eq(pick["horse_no"]), "horse_id"]
            if len(selected) != 1 or not horse_id or str(selected.iloc[0]) != horse_id:
                continue
            result = official_result(race, pick["horse_no"])
            if result is None:
                continue
            updated = connection.execute(
                "UPDATE paper_picks SET payout_yen=?, settled_at=?, result=? WHERE race_id=? AND payout_yen IS NULL",
                (result["payout_yen"], timestamp_text(as_of), json.dumps(result), pick["race_id"]),
            )
            settled += updated.rowcount
    return settled


def settle_captures(connection, *, as_of):
    pending = connection.execute(
        "SELECT race_id, start_at FROM paper_picks WHERE payout_yen IS NULL AND start_at < ?",
        (timestamp_text(as_of),),
    ).fetchall()
    pending_ids = {row["race_id"] for row in pending}
    if not pending_ids:
        return 0
    captures = connection.execute(
        """
        SELECT payload FROM captures WHERE source='race' AND observed_at<=? AND observed_at>?
        ORDER BY observed_at DESC, published_at DESC
        """,
        (timestamp_text(as_of), min(row["start_at"] for row in pending)),
    )
    settled = 0
    for capture in captures:
        entries = pd.DataFrame.from_records(
            row for row in capture_rows(capture) if row["race_id"] in pending_ids
        )
        if entries.empty:
            continue
        settled += settle_results(connection, entries, as_of=as_of)
        pending_ids.difference_update(entries["race_id"])
        if not pending_ids:
            break
    return settled


def paper_summary(connection):
    row = connection.execute(
        "SELECT COUNT(*) AS picks, COUNT(payout_yen) AS settled, COALESCE(SUM(payout_yen),0) AS returns FROM paper_picks"
    ).fetchone()
    recent = connection.execute(
        """
        SELECT race_id, horse_no, settled_at, result FROM paper_picks
        WHERE result IS NOT NULL ORDER BY settled_at DESC, start_at DESC LIMIT 20
        """,
    )
    staked = row["settled"] * 100
    return {
        "paper_picks": row["picks"],
        "settled": row["settled"],
        "pending": row["picks"] - row["settled"],
        "settled_stake_yen": staked,
        "return_yen": row["returns"],
        "net_yen": row["returns"] - staked,
        "roi": row["returns"] / staked if staked else None,
        "recent_results": [{"race_id": item["race_id"], "horse_no": item["horse_no"],
                            "settled_at": item["settled_at"], **json.loads(item["result"])} for item in recent],
    }


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def send_discord(webhook, message):
    payload = json.dumps({"content": message, "allowed_mentions": {"parse": []}}).encode("utf-8")
    request = urllib.request.Request(
        webhook + "?wait=true", data=payload, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "OiRacingPaper/1.0"},
    )
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(request, timeout=8) as response:
            if response.status not in (200, 204):
                raise RuntimeError(f"Discord HTTP {response.status}")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Discord HTTP {exc.code}") from None
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Discordへの送信結果を確認できません ({type(exc).__name__})") from None


def notify_pending(connection, webhook, *, clock=now_utc):
    if not WEBHOOK_PATTERN.fullmatch(webhook):
        raise ValueError("環境変数 DISCORD_WEBHOOK_URL に正しいWebhook URLを設定してください")
    candidates = connection.execute(
        "SELECT race_id, payload, start_at FROM paper_picks WHERE notification_state='pending' ORDER BY start_at"
    ).fetchall()
    sent = 0
    for row in candidates:
        as_of = timestamp(clock())
        pick = json.loads(row["payload"])
        if as_of >= timestamp(pick["expires_at"]):
            with connection:
                connection.execute(
                    "UPDATE paper_picks SET notification_state='expired' WHERE race_id=? AND notification_state='pending'",
                    (row["race_id"],),
                )
            continue
        if not healthy_sources(connection):
            continue
        cutoff = timestamp(pick["decision_at"])
        earlier = race_frame(latest_capture(connection, "race", cutoff), cutoff)
        current_capture = latest_capture(connection, "race", as_of)
        current = race_frame(current_capture, as_of, max_age_seconds=pick["policy"]["max_odds_age_seconds"])
        if earlier.empty or current.empty:
            continue
        earlier = earlier.loc[earlier["race_id"] == row["race_id"]]
        current = current.loc[current["race_id"] == row["race_id"]]
        if not valid_roster(current, require_declared=True) or earlier.empty or not field_matches(current, earlier):
            continue
        latest_odds = latest_capture(connection, "odds", as_of)
        if current_capture["live"] != 1 or latest_odds is None or latest_odds["live"] != 1:
            continue
        policy = DecisionPolicy(**pick["policy"])
        if (as_of - timestamp(latest_odds["published_at"])).total_seconds() > policy.max_odds_age_seconds:
            continue
        quotes = odds_frame([latest_odds])
        prices = quotes.loc[quotes["race_id"].eq(row["race_id"])].set_index("horse_no")["odds"]
        active = current.loc[current["status"].eq("active"), "horse_no"]
        if prices.index.has_duplicates or set(prices.index) != set(active):
            continue
        odds = float(prices.loc[pick["horse_no"]])
        expected = pick["probability"] * odds
        if not (policy.min_odds <= odds <= policy.max_odds and expected >= policy.min_expected_return):
            continue
        current_quote = {**pick, "odds": odds, "expected_return": expected,
                         "observed_at": latest_odds["observed_at"], "published_at": latest_odds["published_at"]}
        runner = {**pick, "race_name": current["race_name"].iloc[0] if "race_name" in current else ""}
        message = preview_message(current_quote, runner, row["start_at"], cutoff, research=False)
        with connection:
            claimed = connection.execute(
                "UPDATE paper_picks SET notification_state='sending' WHERE race_id=? AND notification_state='pending'",
                (row["race_id"],),
            ).rowcount
        if not claimed:
            continue
        try:
            send_discord(webhook, message)
        except (RuntimeError, OSError):
            with connection:
                connection.execute(
                    "UPDATE paper_picks SET notification_state='uncertain' WHERE race_id=?",
                    (row["race_id"],),
                )
            raise
        with connection:
            connection.execute("UPDATE paper_picks SET notification_state='sent' WHERE race_id=?", (row["race_id"],))
        sent += 1
    return sent


def load_validated_policy(path, model_path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if (values.get("validated") is not True or values.get("mode") != "snapshots"
            or values.get("model_sha256") != model_hash):
        raise ValueError("発走前オッズで検証済みの購入条件と対応するモデルが必要です")
    return DecisionPolicy(**values["policy"]), date.fromisoformat(values["holdout_through"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="SQLite database path")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Archive official daily ZIP packets")
    capture.add_argument("--live", action="store_true")
    capture.add_argument("--race-zip")
    capture.add_argument("--odds-zip")
    capture.add_argument("--observed-at")
    predict = commands.add_parser("predict", help="Predict upcoming races and preview paper picks")
    predict.add_argument("--model", required=True)
    predict.add_argument("--history", required=True)
    policy_args = predict.add_mutually_exclusive_group()
    policy_args.add_argument("--policy", help="Validated as-of odds policy for this model")
    policy_args.add_argument("--research-policy", help="Experimental policy JSON. Local previews and paper ledger only.")
    predict.add_argument("--as-of", help="Recorded replay timestamp. Omit for live clock.")
    settle = commands.add_parser("settle", help="Settle from a canonical CSV/ZIP or recorded daily packets")
    settle.add_argument("results", nargs="?")
    settle.add_argument("--as-of")
    export = commands.add_parser("export", help="Export recorded odds snapshots for validation")
    export.add_argument("output")
    export_racecards = commands.add_parser("export-cards", help="Export recorded racecards for validation")
    export_racecards.add_argument("output")
    notify = commands.add_parser("notify", help="Send eligible previews by explicit authorization")
    notify.add_argument("--confirm-discord", required=True, action="store_true")
    args = parser.parse_args(argv)

    try:
        with closing(open_database(args.db)) as connection:
            if args.command == "capture":
                output = capture_once(connection, live=args.live, race_zip=args.race_zip, odds_zip=args.odds_zip,
                                      observed_at=args.observed_at)
            elif args.command == "export":
                output = {"exported_odds_rows": export_odds(connection, args.output)}
            elif args.command == "export-cards":
                output = {"exported_card_rows": export_cards(connection, args.output)}
            elif args.command == "predict":
                policy, holdout_through = None, None
                if args.policy:
                    policy, holdout_through = load_validated_policy(args.policy, args.model)
                elif args.research_policy:
                    policy = DecisionPolicy(**json.loads(Path(args.research_policy).read_text(encoding="utf-8")))
                model, history = load_model(args.model), read_runners(args.history)
                as_of = timestamp(args.as_of) if args.as_of else now_utc()
                output = predict_once(connection, model, history, as_of=as_of, policy=policy,
                                      research=bool(args.research_policy), holdout_through=holdout_through,
                                      clock=now_utc if not args.as_of else None)
            elif args.command == "settle":
                as_of = timestamp(args.as_of) if args.as_of else now_utc()
                if args.results and args.results.lower().endswith(".zip"):
                    results = pd.DataFrame.from_records(parse_race_zip(args.results, completed_only=False))
                elif args.results:
                    results = read_runners(args.results)
                else:
                    results = None
                newly_settled = (settle_captures(connection, as_of=as_of) if results is None
                                 else settle_results(connection, results, as_of=as_of))
                output = {"newly_settled": newly_settled, **paper_summary(connection)}
            else:
                output = {"sent": notify_pending(connection, os.environ.get("DISCORD_WEBHOOK_URL", ""))}
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False, default=str))
        return 0
    except (ValueError, TypeError, OSError, RuntimeError, sqlite3.Error, KeyError, zipfile.BadZipFile, zlib.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
