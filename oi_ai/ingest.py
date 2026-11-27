"""Read the NAR's official race and win-odds ZIP files into entrant-level CSV."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sqlite3
import tempfile
import unicodedata
import zipfile
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


TOKYO = ZoneInfo("Asia/Tokyo")
VENUE = "大井"
BASE_URL = "https://www.keiba.go.jp/KeibaWeb/DataDownload/"
DOWNLOAD_LIMIT = 80 * 1024 * 1024
MEMBER_LIMIT = 100 * 1024 * 1024
NAR_YEAR = r"(?:199[89]|20\d{2})"
MEMBER_NAME = re.compile(
    NAR_YEAR + r"\d{2}(?:\d{2})?(?:_0[1-3])?_(racelist|horselist|payback|odds)\.csv",
    re.IGNORECASE,
)
SCRATCHES = {"出走取消", "取消", "競走除外", "除外", "発走除外"}
VOID_RACE_MARKERS = {"競走取止め", "競走取止", "競走不成立"}
CSV_FIELDS = (
    "race_id", "start_at", "venue", "race_no", "horse_id", "horse_no", "horse_name",
    "jockey_id", "trainer_id", "distance_m", "gate", "class_name", "surface", "going",
    "sex", "age", "weight_kg", "body_weight_kg", "body_weight_change_kg", "status",
    "finish_position", "finish_time_seconds", "payout_yen", "final_odds",
    "race_name", "race_kind", "race_condition", "course_direction", "weather", "prize_yen",
    "declared_field_size",
    "career_form", "venue_form", "distance_form", "jockey_form", "finish_popularity",
    "finish_margin", "last_3f_seconds", "settlement",
)
HEADERS = {
    "racelist": {1: "競走年月日", 2: "レース番号", 3: "発走時刻", 21: "芝ダート区分", 23: "距離"},
    "horselist": {1: "競走年月日", 2: "レース番号", 5: "馬番", 6: "馬名", 10: "生年月日", 31: "着順"},
    "payback": {1: "競走年月日", 2: "レース番号", 4: "単勝組番", 5: "単勝払戻金(円)"},
    "odds": {1: "競走年月日", 2: "レース番号", 3: "賭式", 4: "番号1", 7: "オッズ"},
}


def _text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip()


def _get(row: list[str], index: int) -> str:
    return _text(row[index]) if index < len(row) else ""


def _int(value: str) -> int | None:
    return int(value) if re.fullmatch(r"[+-]?\d+", value) else None


def _float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _seconds(value: str) -> float | None:
    match = re.fullmatch(r"(\d*)([0-5]\d)(\d)", value)
    if match is None:
        match = re.fullmatch(r"(?:(\d+):)?([0-5]\d)\.(\d)", value)
    if match is None:
        return None
    minutes, seconds, tenth = match.groups()
    return 60 * int(minutes or 0) + int(seconds) + int(tenth) / 10


def _class_name(name: str, kind: str) -> str:
    classes = re.findall(r"(?<![A-Z])[ABC][123](?!\d)", name.upper())
    if classes:
        return "/".join(dict.fromkeys(classes))
    grade = re.search(r"(?:JPN|G)(?:III|II|I|[1-3])", name.upper()) if kind == "重賞" else None
    age = re.match(r"[2-9]歳(?:以上)?", name)
    return grade[0] if grade else age[0] if age else kind


def _identity(*values: str) -> str:
    return ":".join("".join(value.split()) for value in values)


def race_id_for(date: str, venue: str, race_no: int) -> str:
    return f"{date}-{venue}-{race_no:02d}"


def _race_key(row: list[str]) -> tuple[str, int]:
    date, race_no = _get(row, 1), _int(_get(row, 2))
    if not re.fullmatch(NAR_YEAR + r"\d{4}", date) or not race_no or not 1 <= race_no <= 99:
        raise ValueError(f"invalid NAR date or race number: {date!r}, {race_no!r}")
    return date, race_no


def _open_zip(source: str | Path | bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(source) if isinstance(source, bytes) else source)


def _members(archive: zipfile.ZipFile, kind: str) -> list[zipfile.ZipInfo]:
    matches = []
    for entry in archive.infolist():
        match = MEMBER_NAME.fullmatch(entry.filename.rsplit("/", 1)[-1])
        if match and match[1].lower() == kind:
            if entry.file_size > MEMBER_LIMIT:
                raise ValueError(f"NAR CSV exceeds {MEMBER_LIMIT} bytes: {entry.filename}")
            matches.append(entry)
    if kind != "odds" and len(matches) > 1:
        raise ValueError(f"duplicate {kind} member")
    return matches


def _rows(archive: zipfile.ZipFile, entry: zipfile.ZipInfo, kind: str, venue: str):
    # Detect the supported encoding from the NAR's Japanese header (or first row).
    with archive.open(entry) as binary:
        first_line = binary.readline()
    try:
        first_line.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        encoding = "cp932"
    with archive.open(entry) as binary, io.TextIOWrapper(binary, encoding=encoding, newline="") as text:
        reader = csv.reader(text, strict=True)
        for index, row in enumerate(reader):
            if not row:
                continue
            if index == 0 and _get(row, 0) in {"競馬場", "競馬場名"}:
                if any(_get(row, position) != header for position, header in HEADERS[kind].items()):
                    raise ValueError(f"unexpected NAR {kind} header: {entry.filename}")
                continue
            if row[0] == venue or _get(row, 0) == venue:
                yield row


def parse_race_zip(
    source: str | Path | bytes, *, completed_only: bool = True, venue: str = VENUE
) -> list[dict]:
    """Return canonical entries, optionally including incomplete and upcoming races."""
    races: dict[str, dict] = {}
    entrants: dict[str, dict[int, dict]] = defaultdict(dict)
    payouts: dict[str, dict[int, int]] = defaultdict(dict)
    with _open_zip(source) as archive:
        race_members = _members(archive, "racelist")
        horse_members = _members(archive, "horselist")
        if not race_members or not horse_members:
            raise ValueError("NAR ZIP must contain racelist and horselist CSVs")
        for row in _rows(archive, race_members[0], "racelist", venue):
            date, race_no = _race_key(row)
            race_id = race_id_for(date, venue, race_no)
            time = _get(row, 3)
            if not time or time == "0000":
                # Some abandoned races have no scheduled start and no result.
                continue
            if not re.fullmatch(r"\d{3,4}", time):
                raise ValueError(f"invalid NAR post time for {race_id}: {time!r}")
            start = datetime.strptime(date + time.zfill(4), "%Y%m%d%H%M").replace(tzinfo=TOKYO)
            race_name, kind = _get(row, 5), _get(row, 4)
            if race_id in races:
                raise ValueError(f"duplicate NAR race: {race_id}")
            races[race_id] = {
                "race_id": race_id, "start_at": start.isoformat(), "venue": venue, "race_no": race_no,
                "race_name": race_name, "race_kind": kind, "class_name": _class_name(race_name, kind),
                "surface": _get(row, 21), "course_direction": _get(row, 22),
                "distance_m": _int(_get(row, 23)), "weather": _get(row, 24), "going": _get(row, 25),
                "declared_field_size": _int(_get(row, 26)),
                "race_condition": _get(row, 27), "prize_yen": _int(_get(row, 28)),
            }
        for row in _rows(archive, horse_members[0], "horselist", venue):
            date, race_no = _race_key(row)
            race_id = race_id_for(date, venue, race_no)
            if race_id not in races:
                continue
            horse_no, name = _int(_get(row, 5)), _get(row, 6)
            if not horse_no or horse_no <= 0 or not name:
                raise ValueError(f"invalid NAR runner in {race_id}")
            if horse_no in entrants[race_id]:
                raise ValueError(f"duplicate NAR runner {race_id} #{horse_no}")
            birth = _get(row, 10)
            jockey, trainer = _get(row, 14), _get(row, 18)
            finish, margin = _get(row, 31), _get(row, 33)
            scratched = finish in SCRATCHES or margin in SCRATCHES
            position = _int(finish)
            if position is not None and position < 1:
                position = None
            entrants[race_id][horse_no] = {
                **races[race_id],
                "horse_no": horse_no, "horse_name": name,
                "horse_id": _identity("nar", name, birth) if re.fullmatch(r"(?:19|20)\d{6}", birth)
                else _identity("nar-entry", race_id, str(horse_no)),
                "gate": _int(_get(row, 3)), "sex": _get(row, 7), "age": _int(_get(row, 8)),
                "jockey_id": _identity("nar", jockey, _get(row, 15)) if jockey else "",
                "trainer_id": _identity("nar", trainer, _get(row, 19)) if trainer else "",
                "weight_kg": _float(_get(row, 16).lstrip("▲△☆◇★")),
                "body_weight_kg": _int(_get(row, 22)),
                "body_weight_change_kg": _int(_get(row, 23)), "status": "scratched" if scratched else "active",
                "career_form": _get(row, 24), "venue_form": _get(row, 27),
                "distance_form": _get(row, 28), "jockey_form": _get(row, 17),
                "finish_position": position, "finish_time_seconds": _seconds(_get(row, 32)),
                "finish_margin": margin, "last_3f_seconds": _float(_get(row, 34)),
                "finish_popularity": _int(_get(row, 35)), "final_odds": None,
                "settlement": "unknown", "payout_yen": None,
            }
        for entry in _members(archive, "payback"):
            for row in _rows(archive, entry, "payback", venue):
                date, race_no = _race_key(row)
                race_id = race_id_for(date, venue, race_no)
                horse_no, payout = _int(_get(row, 4)), _int(_get(row, 5))
                if race_id not in entrants or not horse_no or not payout or payout < 100:
                    continue
                if payouts[race_id].setdefault(horse_no, payout) != payout:
                    raise ValueError(f"conflicting NAR win payouts for {race_id} #{horse_no}")

    rows = []
    for race_id, horses in entrants.items():
        winners = {
            number for number, horse in horses.items()
            if horse["status"] == "active" and horse["finish_position"] == 1
        }
        if completed_only and not winners:
            continue
        official = payouts.get(race_id, {})
        if winners and winners == official.keys():
            for horse_no, horse in horses.items():
                if horse["status"] == "scratched":
                    horse.update(settlement="refund", payout_yen=100)
                elif horse_no in winners:
                    horse.update(settlement="win", payout_yen=official[horse_no])
                else:
                    horse.update(settlement="loss", payout_yen=0)
        elif not winners and not official and races[race_id]["declared_field_size"] == len(horses):
            active = [horse for horse in horses.values() if horse["status"] == "active"]
            if active and all(horse["finish_margin"] in VOID_RACE_MARKERS for horse in active):
                for horse in horses.values():
                    horse.update(settlement="refund", payout_yen=100)
        rows.extend(horses.values())
    return sorted(rows, key=lambda row: (row["start_at"], row["race_id"], row["horse_no"]))


def parse_odds_zip(source: str | Path | bytes, *, venue: str = VENUE) -> list[dict]:
    """Return win prices. The caller assigns observation times for daily data."""
    odds = {}
    with _open_zip(source) as archive:
        members = _members(archive, "odds")
        if not members:
            raise ValueError("NAR ZIP must contain odds CSVs")
        for entry in members:
            for row in _rows(archive, entry, "odds", venue):
                if _get(row, 3) not in {"単勝", "単勝式"}:
                    continue
                date, race_no = _race_key(row)
                number, price = _int(_get(row, 4)), _float(_get(row, 7))
                if not number or number <= 0 or price is None or price < 1:
                    continue
                key = (race_id_for(date, venue, race_no), number)
                if odds.setdefault(key, price) != price:
                    raise ValueError(f"conflicting NAR win odds for {key}")
    return [{"race_id": race_id, "horse_no": number, "odds": odds[(race_id, number)]}
            for race_id, number in sorted(odds)]


def import_archives(races: list[Path], odds: list[Path], output: Path) -> dict:
    """Join historical race ZIPs to explicitly labeled official monthly final odds."""
    records = {}
    for source in races:
        for row in parse_race_zip(source):
            key = (row["race_id"], row["horse_no"])
            if records.setdefault(key, row) != row:
                raise ValueError(f"conflicting NAR runner rows {key}")
    if not records:
        raise ValueError("no completed Oi races found in the input ZIPs")
    final_odds = {}
    for source in odds:
        with _open_zip(source) as archive:
            members = _members(archive, "odds")
            if not members or any(not re.fullmatch(
                r"20\d{4}_0[1-3]_odds\.csv", entry.filename.rsplit("/", 1)[-1], re.IGNORECASE
            ) for entry in members):
                raise ValueError(f"use monthly final odds ZIPs for historical import: {source}")
        for row in parse_odds_zip(source):
            key = (row["race_id"], row["horse_no"])
            if key in records and records[key]["status"] == "active":
                if final_odds.setdefault(key, row["odds"]) != row["odds"]:
                    raise ValueError(f"conflicting NAR monthly odds {key}")
    rows = sorted(records.values(), key=lambda row: (row["start_at"], row["race_id"], row["horse_no"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", dir=output.parent, encoding="utf-8", newline="", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in rows:
                key = (row["race_id"], row["horse_no"])
                writer.writerow({**row, "final_odds": final_odds.get(key)})
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return {
        "races": len({row["race_id"] for row in rows}),
        "entrants": len(rows),
        "scratched": sum(row["status"] == "scratched" for row in rows),
        "entrants_with_final_odds": len(final_odds),
        "first_start_at": rows[0]["start_at"], "last_start_at": rows[-1]["start_at"],
    }


def _record_download_attempt(cache: Path, archive_name: str, now: datetime) -> None:
    # Record before requesting, including failed attempts, across processes sharing the cache.
    with closing(sqlite3.connect(cache / ".nar-downloads.sqlite3")) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS attempts (name TEXT PRIMARY KEY, requested_at REAL)")
        previous = connection.execute(
            "SELECT requested_at FROM attempts WHERE name = ?", (archive_name,),
        ).fetchone()
        if previous and now.timestamp() - previous[0] < timedelta(days=1).total_seconds():
            raise ValueError(f"NAR monthly file already requested within 24 hours: {archive_name}")
        connection.execute(
            "INSERT OR REPLACE INTO attempts VALUES (?, ?)", (archive_name, now.timestamp()),
        )


def download_month(month: str, kind: str, cache: Path, *, refresh: bool = False) -> Path:
    """Download one official monthly ZIP with a 24-hour per-file attempt guard."""
    if not re.fullmatch(NAR_YEAR + r"-(?:0[1-9]|1[0-2])", month):
        raise ValueError("use YYYY-MM at or after 1998-01")
    if kind not in {"race", "odds"}:
        raise ValueError("kind must be race or odds")
    now = datetime.now(TOKYO)
    if month > now.strftime("%Y-%m") or (kind == "odds" and month < "2026-03"):
        raise ValueError("month outside the published NAR availability")
    year, month_number = map(int, month.split("-"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{year}{month_number:02d}-{kind}.zip"
    if path.exists() and not refresh:
        return path
    _record_download_attempt(cache, path.name, now)
    endpoint = "RaceDataDownload" if kind == "race" else "OddsDataDownload"
    query = urlencode({"type": "monthly", "k_year": year, "k_month": month_number})
    request = Request(BASE_URL + endpoint + "?" + query, headers={"User-Agent": "OiPaperResearch/1.0"})
    temporary = path.with_suffix(".partial")
    try:
        with urlopen(request, timeout=50) as response, temporary.open("wb") as stream:
            while chunk := response.read(256 * 1024):
                if stream.tell() + len(chunk) > DOWNLOAD_LIMIT:
                    raise ValueError("NAR ZIP exceeds the download size limit")
                stream.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("NAR did not return a ZIP")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("import", help="normalize official ZIPs already downloaded")
    ingest.add_argument("--race", type=Path, nargs="+", required=True)
    ingest.add_argument("--odds", type=Path, nargs="+", default=[])
    ingest.add_argument("--output", type=Path, required=True)
    download = commands.add_parser("download", help="fetch one monthly NAR archive")
    download.add_argument("month", help="YYYY-MM")
    download.add_argument("--kind", choices=("race", "odds"), default="race")
    download.add_argument("--cache", type=Path, required=True, help="shared ZIP cache")
    download.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "download":
            print(download_month(args.month, args.kind, args.cache, refresh=args.refresh))
        else:
            print(json.dumps(import_archives(args.race, args.odds, args.output), ensure_ascii=False))
    except (ValueError, OSError, csv.Error, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
