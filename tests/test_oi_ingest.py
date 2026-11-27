import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from oi_ai.ingest import download_month, import_archives, parse_odds_zip, parse_race_zip


def make_zip(members, *, encoding="utf-8-sig"):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, rows in members.items():
            text = io.StringIO()
            csv.writer(text).writerows(rows)
            archive.writestr(name, text.getvalue().encode(encoding))
    return data.getvalue()


def horse_row(race_no, horse_no, name, *, status="", rank="", birth="20210308", time=""):
    row = [""] * 36
    row[:9] = ["大井", "20261004", race_no, "1", "白", horse_no, name, "牡", "5"]
    row[10:20] = [birth, "種牡馬", "母馬", "", "騎手", "大井", "▲51", "1-0-1-3", "調教師", "大井"]
    row[22:29] = ["489", "+2", "2-0-1-3", "", "", "1-0-1-2", "1-0-0-3"]
    row[31:36] = [rank, time, status, "38.2" if time else "", "8" if rank else ""]
    return row


class RaceArchiveTest(unittest.TestCase):
    def test_entries_settlement_and_dead_heat(self):
        entries = make_zip({
            "202610_racelist.csv": [
                ["大井", "20261004", 1, "1345", "特別", "Ｂ２四Ｂ３二"] + [""] * 15
                + ["ダート", "右", "1200", "晴", "稍重", "4", "サラ系 一般 別定", "1500000"],
                ["大井", "20261004", 2, "1415", "普通", "２歳新馬"],
            ],
            "202610_horselist.csv": [
                horse_row(1, 1, "マルイチ", rank="1", time="1135"),
                horse_row(1, 2, "マルニ", rank="1", status="同着", time="1:13.5"),
                horse_row(1, 3, "マルサン", status="競走中止"),
                horse_row(1, 4, "マルヨン", status="競走除外"),
                horse_row(2, 1, "マルゴ", birth=""),
            ],
            "202610_payback.csv": [
                ["大井", "20261004", 1, "", "1", "340", "5"],
                ["大井", "20261004", 1, "", "2", "470", "7"],
                ["大井", "20261004", 1, "", "", "", ""],
            ],
        }, encoding="cp932")
        rows = parse_race_zip(entries)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["payout_yen"] for r in rows], [340, 470, 0, 100])
        self.assertEqual([r["settlement"] for r in rows], ["win", "win", "loss", "refund"])
        self.assertEqual(rows[0]["start_at"], "2026-10-04T13:45:00+09:00")
        self.assertEqual(rows[0]["class_name"], "B2/B3")
        self.assertEqual(rows[0]["weight_kg"], 51.0)
        self.assertEqual(rows[0]["finish_time_seconds"], 73.5)
        self.assertEqual(rows[1]["finish_time_seconds"], 73.5)
        self.assertEqual(rows[0]["horse_id"], "nar:マルイチ:20210308")
        self.assertEqual(rows[2]["status"], "active")
        self.assertEqual(rows[3]["status"], "scratched")
        self.assertIsNone(rows[2]["finish_position"])
        future = parse_race_zip(entries, completed_only=False)[-1]
        self.assertEqual(future["horse_id"], "nar-entry:20261004-大井-02:1")
        self.assertIsNone(future["payout_yen"])

    def test_official_race_cancellation_refunds_complete_field(self):
        entries = make_zip({
            "202610_racelist.csv": [
                ["大井", "20261004", 1, "1345"] + [""] * 22 + ["2"],
                ["大井", "20261004", 2, "1415"] + [""] * 22 + ["3"],
            ],
            "202610_horselist.csv": [
                horse_row(1, 1, "マルイチ", status="競走取止め"),
                horse_row(1, 2, "マルニ", status="出走取消"),
                horse_row(2, 1, "マルサン", status="競走不成立"),
                horse_row(2, 2, "マルヨン", status="競走不成立"),
            ],
        })
        self.assertEqual(parse_race_zip(entries), [])
        rows = parse_race_zip(entries, completed_only=False)
        self.assertEqual([r["payout_yen"] for r in rows], [100, 100, None, None])

    def test_monthly_odds_are_only_joined_to_active_entries(self):
        archives = {
            "races.zip": make_zip({
                "202610_racelist.csv": [["大井", "20261004", 1, "1345", "特別", "試験"]],
                "202610_horselist.csv": [
                    horse_row(1, 1, "マルイチ", rank="1", time="594"),
                    horse_row(1, 2, "マルニ", status="出走取消"),
                ],
            }),
            "odds.zip": make_zip({
                "202610_01_odds.csv": [
                    ["大井", "20261004", 1, "単勝", 1, "", "", "3.4"],
                    ["大井", "20261004", 1, "単勝", 2, "", "", "15.4"],
                    ["川崎", "20261004", 1, "単勝", 1, "", "", "2.2"],
                    ["大井", "20261004", 1, "馬単", 1, 2, "", "30.4"],
                ],
                "202610_02_odds.csv": [["大井", "20261018", 1, "単勝", 1, "", "", "8.7"]],
            }),
            "daily.zip": make_zip({
                "20261004_odds.csv": [["大井", "20261004", 1, "単勝", 1, "", "", "2.4"]],
            }),
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, data in archives.items():
                (directory / name).write_bytes(data)
            output = directory / "results.csv"
            stats = import_archives([directory / "races.zip"], [directory / "odds.zip"], output)
            self.assertEqual(stats["entrants_with_final_odds"], 1)
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["final_odds"] for r in rows], ["3.4", ""])
            self.assertEqual(rows[0]["finish_time_seconds"], "59.4")
            # No payout was published in this fixture. The race can still train the win model.
            self.assertEqual([r["payout_yen"] for r in rows], ["", ""])
            with self.assertRaisesRegex(ValueError, "monthly final odds"):
                import_archives([directory / "races.zip"], [directory / "daily.zip"], output)
            self.assertEqual(len(parse_odds_zip(directory / "daily.zip")), 1)

    def test_failed_download_still_enforces_interval_and_cache_is_reusable(self):
        archive = make_zip({"202610_racelist.csv": []})
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with patch("oi_ai.ingest.urlopen", side_effect=OSError("network down")) as download:
                with self.assertRaises(OSError):
                    download_month("2025-12", "race", cache)
                with self.assertRaisesRegex(ValueError, "within 24 hours"):
                    download_month("2025-12", "race", cache)
                self.assertEqual(download.call_count, 1)
            with patch("oi_ai.ingest.urlopen", return_value=io.BytesIO(archive)) as download:
                path = download_month("2025-11", "race", cache)
                self.assertEqual(path.read_bytes(), archive)
                self.assertEqual(download_month("2025-11", "race", cache), path)
                self.assertEqual(download.call_count, 1)


if __name__ == "__main__":
    unittest.main()
