import hashlib
import json
import shutil
import tempfile
import unittest
import urllib.error
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from oi_ai import runtime
from oi_ai.evaluation import DecisionPolicy


RACE_ID = "20261027-大井-01"
START = datetime.fromisoformat("2026-10-27T14:20:00+09:00")
CUTOFF = START - timedelta(minutes=5)
OBSERVED = CUTOFF - timedelta(seconds=30)
PUBLISHED = OBSERVED - timedelta(seconds=30)
WEBHOOK = "https://discord.com/api/webhooks/1/example"


class TestModel:
    trained_through = "2026-10-25"

    def predict(self, features):
        return features.assign(
            probability=np.where(features["horse_no"].eq(1), 0.65, 0.35),
            rank=features["horse_no"],
            score=70.0,
            uncertainty=0.2,
        )


def runners():
    return [
        {
            "race_id": RACE_ID, "start_at": START.isoformat(), "venue": "大井",
            "horse_id": f"horse-{no}", "horse_no": no, "horse_name": f"サンプル{no}",
            "status": "active", "declared_field_size": 2, "finish_position": None,
            "payout_yen": None,
        }
        for no in (1, 2)
    ]


def quotes():
    return [
        {"race_id": RACE_ID, "horse_no": 1, "odds": 2.4},
        {"race_id": RACE_ID, "horse_no": 2, "odds": 2.1},
    ]


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.connection = runtime.open_database(":memory:")
        self.addCleanup(self.connection.close)
        self.policy = DecisionPolicy()
        self.history = pd.DataFrame(columns=["race_id", "start_at", "venue", "horse_id", "horse_no"])

    def seed(self, *, live=False, odds=None, published=PUBLISHED, seen=OBSERVED):
        with self.connection:
            runtime.store_capture(self.connection, "race", published, seen, runners(), live=live)
            runtime.store_capture(self.connection, "odds", published, seen,
                                  quotes() if odds is None else odds, live=live)
        if live:
            for source in ("race", "odds"):
                self.assertTrue(runtime.reserve_capture(self.connection, source, seen))
                with self.connection:
                    runtime.set_capture_state(self.connection, source, seen, "ok")

    def predict(self, *, as_of=CUTOFF, policy=None, **options):
        return runtime.predict_once(self.connection, TestModel(), self.history, as_of=as_of,
                                    policy=policy, **options)

    def test_research_pick_is_idempotent_and_never_queued(self):
        self.seed()
        preview = self.predict()
        self.assertEqual(2, len(preview["races"][0]["runners"]))
        self.assertFalse(preview["paper_picks"])
        self.assertFalse(self.predict(as_of=CUTOFF - timedelta(seconds=1),
                                      policy=self.policy, research=True)["paper_picks"])

        output = self.predict(policy=self.policy, research=True)
        pick, = output["paper_picks"]
        self.assertEqual(1, pick["horse_no"])
        self.assertAlmostEqual(1.56, pick["expected_return"])
        self.assertIn("暫定の研究条件", pick["discord_preview"])
        self.assertTrue(pick["research_policy"])
        self.assertFalse(self.predict(policy=self.policy, research=True)["paper_picks"])
        state = self.connection.execute("SELECT notification_state FROM paper_picks").fetchone()[0]
        self.assertEqual("preview_only", state)
        with patch.object(runtime, "send_discord") as sender:
            self.assertEqual(0, runtime.notify_pending(self.connection, WEBHOOK, clock=lambda: CUTOFF))
        sender.assert_not_called()

    def test_empty_new_quote_packet_prevents_older_price_fallback_and_is_exported(self):
        self.seed()
        latest = CUTOFF - timedelta(seconds=1)
        with self.connection:
            runtime.store_capture(self.connection, "odds", latest, latest, [])
        self.assertFalse(self.predict(policy=self.policy, research=True)["paper_picks"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "odds.csv"
            self.assertEqual(3, runtime.export_odds(self.connection, path))
            odds = pd.read_csv(path)
            self.assertTrue(pd.isna(odds.iloc[-1]["race_id"]))
            self.assertEqual(runtime.timestamp_text(latest), odds.iloc[-1]["observed_at"])
            self.assertTrue(odds["live"].eq(0).all())

    def test_racecard_export_keeps_field_size_and_empty_live_packet(self):
        self.seed(live=True)
        latest = CUTOFF - timedelta(seconds=1)
        with self.connection:
            runtime.store_capture(self.connection, "race", latest, latest, [], live=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cards.csv"
            self.assertEqual(3, runtime.export_cards(self.connection, path))
            cards = pd.read_csv(path)
        self.assertTrue(cards.loc[:1, "declared_field_size"].eq(2).all())
        self.assertTrue(cards["live"].eq(1).all())
        self.assertTrue(pd.isna(cards.iloc[-1]["race_id"]))
        self.assertEqual(runtime.timestamp_text(latest), cards.iloc[-1]["published_at"])

    def test_incomplete_stale_or_post_cutoff_quotes_do_not_make_candidate(self):
        self.seed(odds=quotes()[:1])
        self.assertFalse(self.predict(policy=self.policy)["paper_picks"])
        late = CUTOFF + timedelta(seconds=1)
        with self.connection:
            runtime.store_capture(self.connection, "odds", late, late, quotes())
        self.assertFalse(self.predict(as_of=late, policy=self.policy)["paper_picks"])

        self.connection.execute("DELETE FROM captures WHERE source='odds'")
        stale = CUTOFF - timedelta(minutes=9)
        with self.connection:
            runtime.store_capture(self.connection, "odds", stale, OBSERVED, quotes())
        self.assertFalse(self.predict(policy=self.policy)["paper_picks"])

    def test_changed_or_partial_roster_does_not_make_candidate(self):
        self.seed()
        changed = runners()
        changed[1]["body_weight_kg"] = 480
        after_cutoff = CUTOFF + timedelta(seconds=1)
        with self.connection:
            runtime.store_capture(self.connection, "race", after_cutoff, after_cutoff, changed)
        self.assertFalse(self.predict(as_of=after_cutoff, policy=self.policy)["paper_picks"])

        later = after_cutoff + timedelta(seconds=1)
        with self.connection:
            runtime.store_capture(self.connection, "race", later, later, changed[:1])
        self.assertFalse(self.predict(as_of=later, policy=self.policy)["races"])

    def test_worsened_post_cutoff_odds_stop_pick(self):
        self.seed()
        after_cutoff = CUTOFF + timedelta(seconds=1)
        updated = quotes()
        updated[0]["odds"] = 1.2
        with self.connection:
            runtime.store_capture(self.connection, "odds", after_cutoff, after_cutoff, updated)
        self.assertFalse(self.predict(as_of=after_cutoff, policy=self.policy)["paper_picks"])

        second_update = after_cutoff + timedelta(seconds=1)
        updated[0]["odds"] = 2.0
        with self.connection:
            runtime.store_capture(self.connection, "odds", second_update, second_update, updated)
        pick, = self.predict(as_of=second_update, policy=self.policy)["paper_picks"]
        self.assertEqual(2.4, pick["odds"])
        self.assertEqual(2.0, pick["current_quote"]["odds"])

    def test_model_and_holdout_must_be_from_prior_dates(self):
        self.seed()
        date_of_race = START.date()
        result = self.predict(policy=self.policy, holdout_through=date_of_race)
        self.assertTrue(result["races"])
        self.assertFalse(result["paper_picks"])
        model = TestModel()
        model.trained_through = date_of_race.isoformat()
        output = runtime.predict_once(self.connection, model, self.history, as_of=CUTOFF, policy=self.policy)
        self.assertEqual("model_from_later_period", output["status"])

    def test_failed_live_capture_prevents_selection(self):
        self.seed(live=True)
        new_attempt = OBSERVED + timedelta(minutes=2)
        with patch.object(runtime, "http_get", side_effect=urllib.error.URLError("test failure")):
            with self.assertRaises(urllib.error.URLError):
                runtime.capture_once(self.connection, live=True, clock=lambda: new_attempt)
        self.assertFalse(runtime.healthy_sources(self.connection))
        self.assertFalse(self.predict(as_of=new_attempt, policy=self.policy,
                                      clock=lambda: new_attempt)["paper_picks"])
        self.assertTrue(runtime.reserve_capture(self.connection, "odds", new_attempt))
        self.assertFalse(runtime.reserve_capture(self.connection, "race", new_attempt + timedelta(seconds=119)))
        self.assertTrue(runtime.reserve_capture(self.connection, "race", new_attempt + timedelta(seconds=120)))

    def test_latest_result_settles_idempotently_using_official_payout(self):
        self.seed()
        self.predict(policy=self.policy, research=True)
        result = runners()
        result[0]["finish_position"] = 1
        result[1]["finish_position"] = 2
        self.assertEqual(0, runtime.settle_results(self.connection, pd.DataFrame(result),
                                                   as_of=START + timedelta(minutes=5)))
        result[0]["payout_yen"] = 190
        result[1]["payout_yen"] = 0
        result_time = START + timedelta(minutes=10)
        mismatched = [{**runner, "horse_id": "unrelated"} for runner in result]
        self.assertEqual(0, runtime.settle_results(self.connection, pd.DataFrame(mismatched), as_of=result_time))
        with self.connection:
            runtime.store_capture(self.connection, "race", result_time, result_time, result)
        self.assertEqual(0, runtime.settle_captures(self.connection, as_of=result_time - timedelta(seconds=1)))
        self.assertEqual(1, runtime.settle_captures(self.connection, as_of=result_time))
        self.assertEqual(0, runtime.settle_captures(self.connection, as_of=result_time))
        summary = runtime.paper_summary(self.connection)
        self.assertEqual(190, summary["return_yen"])
        self.assertEqual(90, summary["net_yen"])
        self.assertEqual(1.9, summary["roi"])
        self.assertEqual("win", summary["recent_results"][0]["outcome"])

    def test_refund_and_dead_heat_payout(self):
        result = runners()
        result[0].update(finish_position=1, payout_yen=190)
        result[1].update(finish_position=1, payout_yen=220)
        frame = pd.DataFrame(result)
        payout = runtime.official_result(frame, 2)
        self.assertEqual(220, payout["payout_yen"])
        self.assertEqual(2, len(payout["winners"]))

        result[1].update(finish_position=None, payout_yen=100, status="scratched")
        frame = pd.DataFrame(result)
        payout = runtime.official_result(frame, 2)
        self.assertEqual(100, payout["payout_yen"])
        self.assertEqual("refund", payout["outcome"])

        for runner in result:
            runner.update(finish_position=None, payout_yen=100, status="active", settlement="refund",
                          finish_margin="競走不成立")
        payout = runtime.official_result(pd.DataFrame(result), 1)
        self.assertEqual(100, payout["payout_yen"])
        self.assertEqual("refund", payout["outcome"])

    def test_notification_claim_uncertain_is_not_retried(self):
        self.seed(live=True)
        self.assertTrue(self.predict(policy=self.policy, clock=lambda: CUTOFF)["paper_picks"])
        with patch.object(runtime, "send_discord", side_effect=RuntimeError("unknown")) as sender:
            with self.assertRaisesRegex(RuntimeError, "unknown"):
                runtime.notify_pending(self.connection, WEBHOOK, clock=lambda: CUTOFF)
            self.assertEqual(0, runtime.notify_pending(self.connection, WEBHOOK, clock=lambda: CUTOFF))
        sender.assert_called_once()
        state = self.connection.execute("SELECT notification_state FROM paper_picks").fetchone()[0]
        self.assertEqual("uncertain", state)

    def test_notification_expires_before_start(self):
        self.seed(live=True)
        self.predict(policy=self.policy, clock=lambda: CUTOFF)
        with patch.object(runtime, "send_discord") as sender:
            self.assertEqual(0, runtime.notify_pending(self.connection, WEBHOOK, clock=lambda: START))
        sender.assert_not_called()
        state = self.connection.execute("SELECT notification_state FROM paper_picks").fetchone()[0]
        self.assertEqual("expired", state)

    def test_local_zip_capture_recovers_both_clocks_and_refuses_wrong_time(self):
        fixtures = Path(__file__).parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = {}
            for source in ("race", "odds"):
                local[source] = root / f"20261027_{int(PUBLISHED.timestamp())}_{source}.zip"
                shutil.copyfile(fixtures / f"sample_{source}.zip", local[source])

            with closing(runtime.open_database(root / "paper.sqlite")) as db:
                for _ in range(2):
                    output = runtime.capture_once(db, race_zip=local["race"], odds_zip=local["odds"],
                                                  observed_at=OBSERVED)
                    self.assertEqual("captured", output["status"])
                capture_count = db.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
                self.assertEqual(2, capture_count)
                self.assertEqual(runtime.timestamp_text(PUBLISHED), output["sources"]["odds"]["published_at"])
                self.assertEqual(runtime.timestamp_text(OBSERVED), output["sources"]["odds"]["observed_at"])
                with self.assertRaisesRegex(ValueError, "後です"):
                    runtime.capture_once(db, race_zip=local["race"], odds_zip=local["odds"],
                                         observed_at=PUBLISHED - timedelta(seconds=1))

    def test_validated_policy_binds_artifact_and_testing_date(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            model_path.write_bytes(b"model fixture")
            policy_path = model_path.with_suffix(".json")
            values = {"validated": True, "mode": "snapshots", "policy": {},
                      "model_sha256": hashlib.sha256(b"model fixture").hexdigest(), "holdout_through": "2026-10-01"}
            policy_path.write_text(json.dumps(values))
            policy, holdout = runtime.load_validated_policy(policy_path, model_path)
            self.assertTrue(policy.enabled)
            self.assertEqual(date(2026, 10, 1), holdout)
            model_path.write_bytes(b"unrelated model")
            with self.assertRaises(ValueError):
                runtime.load_validated_policy(policy_path, model_path)
