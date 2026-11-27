import unittest

import pandas as pd

from oi_ai.evaluation import DecisionPolicy
from oi_ai.features import build_features
from oi_ai.replay import prepare_replay


START = pd.Timestamp("2025-11-03T14:00:00+09:00")
CUTOFF = START - pd.Timedelta(minutes=5)


def results():
    return pd.DataFrame({
        "race_id": "oi-1", "start_at": START, "venue": "大井", "horse_id": ["a", "b", "c"],
        "horse_no": [1, 2, 3], "status": "active", "declared_field_size": 3,
        "going": "不良", "body_weight_kg": [515, 516, 517], "finish_position": [1, 2, 3],
        "payout_yen": [280, 0, 0], "final_odds": [2.8, 6.5, 8.2], "finish_time_seconds": 82.5,
    })


def racecard(*, observed=CUTOFF, published=None):
    if published is None:
        published = observed - pd.Timedelta(seconds=30)
    return results().assign(
        going="良", body_weight_kg=[470, 480, 490], finish_position=[2, 3, 1],
        payout_yen=[0, 0, 800], finish_time_seconds=98.7, final_odds=[14, 15, 16],
        published_at=published, observed_at=observed,
    )


class ReplayTest(unittest.TestCase):
    def prepare(self, cards, official=None):
        return prepare_replay(
            results() if official is None else official,
            cards,
            race_ids={"oi-1"},
            policy=DecisionPolicy(),
        )

    def test_uses_only_cutoff_roster_features_and_official_results(self):
        future = racecard(observed=CUTOFF + pd.Timedelta(seconds=1)).assign(going="重")
        cards = pd.concat([future, racecard()], ignore_index=True)
        rebuilt = self.prepare(cards)
        self.assertEqual(rebuilt["going"].tolist(), ["良"] * 3)
        self.assertEqual(rebuilt["body_weight_kg"].tolist(), [470, 480, 490])
        self.assertEqual(rebuilt["finish_position"].tolist(), [1, 2, 3])
        self.assertEqual(rebuilt["payout_yen"].tolist(), [280, 0, 0])
        self.assertEqual(rebuilt["final_odds"].tolist(), [2.8, 6.5, 8.2])
        self.assertNotIn("finish_time_seconds", rebuilt)
        features = build_features(rebuilt, history=results())
        self.assertEqual(features["history_count"].tolist(), [0, 0, 0])

    def test_latest_packet_missing_race_does_not_fallback(self):
        older = racecard(observed=CUTOFF - pd.Timedelta(minutes=1))
        later = racecard().assign(race_id="oi-2")
        self.assertTrue(self.prepare(pd.concat([older, later], ignore_index=True)).empty)
        marker = later.iloc[:1].assign(race_id=None)
        self.assertTrue(self.prepare(pd.concat([older, marker], ignore_index=True)).empty)

    def test_rejects_uncertain_cutoff_roster(self):
        case_cards = [
            racecard().iloc[:2],
            racecard().assign(horse_id=["a", "b", "z"]),
            racecard().assign(horse_no=[1, 2, 2]),
            racecard().assign(start_at=START - pd.Timedelta(minutes=2)),
            racecard().assign(venue="川崎"),
            racecard().assign(declared_field_size=[3, 4, 3]),
            racecard(published=CUTOFF - pd.Timedelta(seconds=481)),
            racecard(published=CUTOFF + pd.Timedelta(seconds=1)),
        ]
        for card in case_cards:
            self.assertTrue(self.prepare(card).empty)

    def test_retains_late_scratch_with_verified_refund(self):
        official = results().assign(status=["active", "active", "scratched"],
                                    finish_position=[1, 2, None], payout_yen=[280, 0, 100])
        rebuilt = self.prepare(racecard(), official)
        self.assertEqual(rebuilt["status"].tolist(), ["active"] * 3)
        self.assertEqual(rebuilt.loc[rebuilt["horse_no"].eq(3), "refund_yen"].iloc[0], 100)
        no_refund = official.assign(payout_yen=[280, 0, None])
        self.assertTrue(self.prepare(racecard(), no_refund).empty)
        impossible = racecard().assign(status=["active", "active", "scratched"])
        self.assertTrue(self.prepare(impossible).empty)


if __name__ == "__main__":
    unittest.main()
