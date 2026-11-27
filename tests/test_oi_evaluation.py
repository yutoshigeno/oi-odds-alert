import json
import math
import unittest
from dataclasses import replace

import pandas as pd

from oi_ai.evaluation import DecisionPolicy, backtest, choose_policy, prediction_metrics, select_candidate


START = pd.Timestamp("2025-11-03T14:00:00+09:00")
CUTOFF = START - pd.Timedelta(minutes=5)


def runner_frame(race_id="oi-1", start=START, *, finishes=(1, 2, 3), payouts=(250, 0, 0)):
    return pd.DataFrame({
        "race_id": race_id,
        "start_at": start.isoformat(),
        "venue": "大井",
        "horse_no": [1, 2, 3],
        "status": "active",
        "probability": [0.55, 0.30, 0.15],
        "uncertainty": [0.10, 0.20, 0.30],
        "finish_position": finishes,
        "payout_yen": payouts,
        "final_odds": [2.5, 3.2, 5.0],
    })


def snapshot(runners, observed=CUTOFF, *, published=None, prices=(2.4, 3.2, 5.0)):
    if published is None:
        published = observed - pd.Timedelta(minutes=1)
    return pd.DataFrame({
        "race_id": runners["race_id"],
        "horse_no": runners["horse_no"],
        "published_at": published.isoformat(),
        "observed_at": observed.isoformat(),
        "odds": prices,
    })


class ProbabilityMetricsTest(unittest.TestCase):
    def test_fractional_targets_for_dead_heats(self):
        normal = runner_frame()
        dead_heat = runner_frame("oi-2", finishes=(3, 1, 1), payouts=(0, 165, 250))
        incomplete = runner_frame("oi-3", finishes=(None, None, None), payouts=(None, None, None))
        scores = prediction_metrics(pd.concat([normal, dead_heat, incomplete]))
        self.assertEqual(scores["n_races"], 2)
        self.assertEqual(scores["n_excluded_races"], 1)
        self.assertEqual(scores["n_runners"], 6)
        tied_log_loss = (-math.log(0.30) - math.log(0.15)) / 2
        self.assertAlmostEqual(scores["log_loss"], (-math.log(0.55) + tied_log_loss) / 2)
        self.assertAlmostEqual(scores["brier_score"], (0.315 + 0.465) / 2)
        self.assertEqual(scores["top1_accuracy"], 0.5)
        self.assertEqual(sum(row["n_runners"] for row in scores["calibration"]), 6)

    def test_baseline_with_missing_probabilities_is_excluded(self):
        runners = runner_frame().assign(form_probability=[0.5, 0.5, None])
        scores = prediction_metrics(runners, "form_probability")
        self.assertEqual(scores["n_excluded_races"], 1)
        self.assertIsNone(scores["top1_accuracy"])
        self.assertIsNone(scores["log_loss"])


class CandidateSelectionTest(unittest.TestCase):
    def setUp(self):
        self.runners = runner_frame()
        self.policy = DecisionPolicy()
        self.odds = snapshot(self.runners)

    def select(self, odds=None, as_of=CUTOFF, runners=None):
        return select_candidate(
            self.runners if runners is None else runners,
            self.odds if odds is None else odds,
            as_of=as_of,
            policy=self.policy,
        )

    def test_uses_receipt_cutoff_and_keeps_result_out_of_selection(self):
        future = snapshot(self.runners, CUTOFF + pd.Timedelta(seconds=1), prices=(1.1, 10.0, 2.0))
        combined = pd.concat([future, self.odds], ignore_index=True)
        pick = self.select(combined)
        self.assertEqual(pick["horse_no"], 1)
        self.assertAlmostEqual(pick["expected_return"], 1.32)
        self.assertEqual(pd.Timestamp(pick["observed_at"]), CUTOFF)
        revised_results = self.runners.assign(finish_position=[3, 2, 1], payout_yen=[0, 0, 920], final_odds=[20, 30, 1.0])
        self.assertEqual(pick, self.select(combined, runners=revised_results))

    def test_fails_closed_for_latest_partial_or_invalid_snapshot(self):
        older = snapshot(self.runners, CUTOFF - pd.Timedelta(minutes=1))
        duplicate = pd.concat([self.odds, self.odds.iloc[:1]])
        partial = pd.concat([older, self.odds.iloc[:2]])
        stale = snapshot(self.runners, published=CUTOFF - pd.Timedelta(seconds=481))
        impossible = snapshot(self.runners, published=CUTOFF + pd.Timedelta(seconds=1))
        malformed = self.odds.assign(odds=[2.4, 0, 5.0])
        mixed = self.odds.copy()
        mixed.loc[0, "published_at"] = CUTOFF.isoformat()
        naive = self.odds.assign(observed_at=CUTOFF.tz_localize(None).isoformat())
        for bad_quote in (duplicate, partial, stale, impossible, malformed, mixed, naive):
            self.assertIsNone(self.select(bad_quote))

    def test_as_of_at_start_and_scratch_field_do_not_select(self):
        self.assertIsNone(self.select(as_of=START))
        scratched = self.runners.assign(status=["active", "active", "scratched"], probability=[0.70, 0.30, 0.0])
        self.assertIsNone(self.select(runners=scratched))
        self.assertEqual(self.select(self.odds.iloc[:2], runners=scratched)["horse_no"], 1)
        uncertain = self.runners.assign(uncertainty=0.95)
        self.assertIsNone(self.select(runners=uncertain))

    def test_latest_capture_omitting_race_does_not_revive_old_quotes(self):
        older = snapshot(self.runners, CUTOFF - pd.Timedelta(minutes=1))
        latest = self.odds.assign(race_id="oi-2")
        combined = pd.concat([older, latest], ignore_index=True)
        self.assertIsNone(self.select(combined))
        replay = backtest(self.runners, combined, policy=self.policy)
        self.assertEqual(replay["metrics"]["n_snapshot_races"], 0)

        empty = latest.iloc[:1].assign(race_id=None, horse_no=float("nan"), odds=float("nan"))
        self.assertIsNone(self.select(pd.concat([older, empty], ignore_index=True)))


class BacktestTest(unittest.TestCase):
    def test_replays_before_cutoff_and_keeps_final_odds_diagnostic_separate(self):
        runners = runner_frame()
        future = snapshot(runners, CUTOFF + pd.Timedelta(seconds=1))
        replay = backtest(runners, future, policy=DecisionPolicy())
        self.assertEqual(replay["metrics"]["n_bets"], 0)
        self.assertEqual(replay["metrics"]["n_snapshot_races"], 0)
        self.assertIsNone(replay["metrics"]["roi"])
        self.assertTrue(replay["uses_pre_cutoff_odds"])

        diagnostic = backtest(runners, future, policy=DecisionPolicy(), mode="final_odds")
        self.assertFalse(diagnostic["uses_pre_cutoff_odds"])
        self.assertIsNone(diagnostic["metrics"]["n_snapshot_races"])
        self.assertEqual(diagnostic["metrics"]["roi"], 2.5)
        self.assertIsNone(diagnostic["bets"][0]["decision_at"])
        self.assertIsNone(diagnostic["bets"][0]["observed_at"])

        disabled = backtest(runners, snapshot(runners), policy=replace(DecisionPolicy(), enabled=False))
        self.assertEqual(disabled["metrics"]["n_snapshot_races"], 1)
        self.assertEqual(disabled["metrics"]["n_bets"], 0)

    def test_official_payouts_refund_and_drawdown(self):
        races = [
            runner_frame("oi-1", START, finishes=(None, 1, 2), payouts=(0, 180, 0)),
            runner_frame("oi-2", START + pd.Timedelta(days=1), finishes=(2, 1, 3), payouts=(0, 180, 0)),
            runner_frame("oi-3", START + pd.Timedelta(days=2), finishes=(None, 1, 2), payouts=(None, 180, 0))
            .assign(refund_yen=[100, 0, 0]),
            runner_frame("oi-4", START + pd.Timedelta(days=3), finishes=(1, 1, 3), payouts=(330, 170, 0)),
            runner_frame("oi-5", START + pd.Timedelta(days=4), finishes=(1, 2, 3), payouts=(None, 0, 0)),
        ]
        odds = [snapshot(runners, CUTOFF + pd.Timedelta(days=index)) for index, runners in enumerate(races)]
        result = backtest(pd.concat(races[::-1]), pd.concat(odds[::-1]), policy=DecisionPolicy())
        metrics = result["metrics"]
        self.assertEqual(metrics["n_bets"], 4)
        self.assertEqual(metrics["n_unsettled"], 1)
        self.assertEqual(metrics["n_refunded"], 1)
        self.assertEqual(metrics["n_snapshot_races"], 5)
        self.assertEqual(metrics["payout_yen"], 430)
        self.assertEqual(metrics["profit_yen"], 30)
        self.assertEqual(metrics["max_drawdown_yen"], 200)
        self.assertEqual(metrics["max_losing_streak"], 2)
        self.assertEqual(metrics["n_settled_days"], 4)
        self.assertEqual(result["strata"]["month"]["2025-11"]["payout_yen"], 430)
        self.assertEqual(result["strata"]["venue"]["大井"]["n_bets"], 4)
        self.assertIsNone(result["roi_interval"])
        self.assertEqual([row["race_id"] for row in result["bets"]], [f"oi-{i}" for i in range(1, 6)])
        json.dumps(result, allow_nan=False)

    def test_losing_ticket_requires_confirmed_race_payment(self):
        race = runner_frame(finishes=(2, 1, 3), payouts=(None, None, None))
        odds = snapshot(race)
        pending = backtest(race, odds, policy=DecisionPolicy())
        self.assertEqual(pending["metrics"]["n_unsettled"], 1)
        self.assertEqual(pending["metrics"]["stake_yen"], 0)
        settled = backtest(race.assign(payout_yen=[None, 420, None]), odds, policy=DecisionPolicy())
        self.assertEqual(settled["metrics"]["n_unsettled"], 0)
        self.assertEqual(settled["metrics"]["stake_yen"], 100)
        self.assertEqual(settled["metrics"]["payout_yen"], 0)

    def test_tuning_minimum_and_bootstrap(self):
        runners = []
        odds = []
        for index in range(20):
            start = START + pd.Timedelta(days=index // 4, minutes=15 * (index % 4))
            race = runner_frame(f"oi-{index}", start)
            runners.append(race)
            odds.append(snapshot(race, start - pd.Timedelta(minutes=5)))
        runners = pd.concat(runners)
        odds = pd.concat(odds)
        policy = DecisionPolicy()
        self.assertFalse(choose_policy(runners, None).enabled)
        self.assertFalse(choose_policy(runners, odds, policies=[policy], min_bets=21).enabled)
        self.assertEqual(choose_policy(runners, odds, policies=[policy], min_bets=20), policy)
        interval = backtest(runners, odds, policy=policy)["roi_interval"]
        self.assertEqual(interval["n_bet_days"], 5)
        self.assertEqual(interval["lower"], 2.5)
        self.assertEqual(interval["upper"], 2.5)


if __name__ == "__main__":
    unittest.main()
