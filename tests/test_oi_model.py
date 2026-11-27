import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from oi_ai.compare import compare_models
from oi_ai.features import build_features
from oi_ai.model import FEATURES, fit_model, load_model, save_model, split_by_date
from oi_ai.train import file_sha256


def entries(days=10):
    result = []
    for day in range(1, days + 1):
        for race_no in (1, 2):
            for number in (1, 2, 3):
                result.append(dict(race_id=f'{day}-{race_no}', start_at=f'2026-01-{day:02d}T1{race_no}:00:00+09:00',
                                   venue='大井', horse_id=str(number), horse_no=number,
                                   distance_m=1200, finish_position=number, final_odds=number * 2,
                                   weight_kg=54 + number, finish_time_seconds=72 + number))
    return pd.DataFrame(result)


class FeatureTest(unittest.TestCase):
    def test_no_current_overnight_or_future_leakage(self):
        data = entries()
        built = build_features(data)
        changed = data.copy()
        future = changed['start_at'].ge('2026-01-05')
        changed.loc[future, 'finish_position'] = 4 - changed.loc[future, 'finish_position']
        changed.loc[future, 'finish_time_seconds'] = 800
        changed['final_odds'] = 42
        rebuilt = build_features(changed.sample(frac=1, random_state=33))
        mask = built['start_at'].dt.day.le(5)
        pd.testing.assert_frame_equal(built.loc[mask, list(FEATURES)], rebuilt.loc[mask, list(FEATURES)])
        self.assertTrue(built.loc[built['start_at'].dt.day.eq(1), 'history_count'].eq(0).all())
        self.assertTrue(built.loc[built['start_at'].dt.day.eq(2), 'history_count'].eq(2).all())

    def test_explicit_history_and_missing_values(self):
        data = entries()
        target = data[data['start_at'].ge('2026-01-10')].drop(columns=['finish_position', 'finish_time_seconds'])
        explicit = build_features(target, history=data)
        direct = build_features(data).tail(6).reset_index(drop=True)
        pd.testing.assert_frame_equal(explicit[list(FEATURES)], direct[list(FEATURES)])

    def test_rejects_non_temporal_and_duplicate_input(self):
        data = entries()
        with self.assertRaisesRegex(ValueError, '重複'):
            build_features(pd.concat([data, data.head(1)]))
        data['start_at'] = data['start_at'].str.removesuffix('+09:00')
        with self.assertRaisesRegex(ValueError, 'タイムゾーン'):
            build_features(data)


class ModelTest(unittest.TestCase):
    def test_split_fit_calibrate_and_roundtrip(self):
        periods = split_by_date(build_features(entries()))
        names = list(periods)
        for left, right in zip(names, names[1:]):
            self.assertLess(periods[left]['_race_date'].max(), periods[right]['_race_date'].min())
        model, report = fit_model(periods['train'], periods['tuning'], periods['calibration'])
        self.assertLessEqual(report['calibration_log_loss_after'], report['calibration_log_loss_before'])
        prediction = model.predict(periods['test'])
        sums = prediction.groupby('race_id')['probability'].sum()
        np.testing.assert_allclose(sums, 1)
        self.assertTrue(prediction['score'].between(0, 100).all())
        self.assertTrue(prediction['uncertainty'].between(0, 1).all())
        self.assertTrue(prediction.groupby('race_id')['rank'].nunique().eq(3).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            save_model(model, path)
            pd.testing.assert_frame_equal(prediction, load_model(path).predict(periods['test']))


    def test_compare_requires_unused_future_races(self):
        periods = split_by_date(build_features(entries(days=7)))
        model, _ = fit_model(periods['train'], periods['tuning'], periods['calibration'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'runners.csv'
            entries().to_csv(data, index=False)
            artifact = root / 'model.joblib'
            save_model(model, artifact)
            policy = {'holdout_through': '2026-01-05', 'model_sha256': file_sha256(artifact), 'validated': False}
            (root / 'policy.json').write_text(json.dumps(policy), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '最終検証期間より後'):
                compare_models(data, root, root, date(2026, 1, 5))
            result = compare_models(data, root, root, date(2026, 1, 7))
            self.assertEqual(result['current']['n_races'], 8)
            self.assertEqual(result['current']['log_loss'], result['candidate']['log_loss'])
            self.assertFalse(result['eligible_for_adoption'])


if __name__ == '__main__':
    unittest.main()
