"""keiba パッケージのテスト。ネットワーク不要。

  python -m unittest discover -s tests -v
リークテストは data/raw/monthly/race/202609.zip, 202610.zip があるときのみ実行。
"""
import shutil
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import backtest as B, config, features as F, ingest as I, model as M, live as L  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_time(self):
        self.assertAlmostEqual(I.parse_time('1170'), 77.0)
        self.assertAlmostEqual(I.parse_time('2043'), 124.3)
        self.assertTrue(np.isnan(I.parse_time('')))

    def test_margin(self):
        self.assertEqual(I.parse_margin('1.1/2'), 1.5)
        self.assertEqual(I.parse_margin('3/4'), 0.75)
        self.assertEqual(I.parse_margin('クビ'), 0.3)
        self.assertEqual(I.parse_margin('大差'), 12.0)

    def test_class(self):
        self.assertEqual(I.parse_class('Ｃ３六', '普通')[0], 'C3')
        self.assertEqual(I.parse_class('ヴァーゴ賞Ｂ１一Ｂ２一選抜特別', '特別')[0], 'B1')
        self.assertEqual(I.parse_class('第２３回 レディスプレリュードJpnII３上牝馬選定馬重賞', '重賞')[0], 'JPN2')
        self.assertEqual(I.parse_class('２歳新馬', '普通')[0], 'NEW')

    def test_corner(self):
        self.assertEqual(F.parse_corner('(10,4),8,(3,6)-7'), {10: 1, 4: 1, 8: 3, 3: 4, 6: 4, 7: 6})


class ProbTest(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        race = np.array(['a'] * 5 + ['b'] * 3)
        p = M.race_softmax(np.random.randn(8), race, T=1.3)
        s = pd.Series(p).groupby(race).sum()
        np.testing.assert_allclose(s.to_numpy(), 1.0)

    def test_strength_index_range(self):
        idx = M.strength_index(np.array([0.5, 0.1, 0.01]), np.array([10, 10, 10]))
        self.assertTrue(((idx >= 0) & (idx <= 100)).all())


class BacktestTest(unittest.TestCase):
    def test_drawdown_streak(self):
        self.assertEqual(B.max_drawdown(np.array([-100, -100, 300, -100])), 200)
        self.assertEqual(B.max_losing_streak(np.array([0, 0, 1, 0, 0, 0])), 3)

    def test_select(self):
        d = pd.DataFrame({'race_id': ['r'] * 3, 'p': [0.5, 0.3, 0.2], 'odds': [1.5, 4.0, 6.0]})
        b = B.select_bets(d, B.Rule(ev_min=1.1, max_per_race=1))
        self.assertEqual(b['odds'].tolist(), [6.0])  # EV 1.2 が最上位


class OddsFreshnessTest(unittest.TestCase):
    def test_stale_and_missing(self):
        now = datetime(2026, 11, 30, 15, 0, tzinfo=config.TZ)
        race = pd.DataFrame({'horse_no': [1, 2, 3]})
        od = pd.DataFrame({'horse_no': [1, 2, 3], 'odds': [2.0, 2.5, 4.0],
                           'published_at': [(now - timedelta(minutes=10)).isoformat()] * 3})
        self.assertFalse(L.check_odds(od, race, now)[0])
        od['published_at'] = (now - timedelta(minutes=2)).isoformat()
        self.assertTrue(L.check_odds(od, race, now)[0])
        self.assertFalse(L.check_odds(od.iloc[:2], race, now)[0])
        od2 = od.assign(odds=[1.2, 1.3, 1.4])
        self.assertFalse(L.check_odds(od2, race, now)[0])


@unittest.skipUnless((config.RAW_MONTHLY / 'race' / '202610.zip').exists(), 'raw data not available')
class LeakageTest(unittest.TestCase):
    """日付Dの特徴量が、D以降の情報(D当日の結果を含む)を消しても変わらないこと。"""

    def test_no_future_leak(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            con = I.connect(tmp / 'a.db')
            for ym in ('202609', '202610'):
                I.ingest_zip(con, config.RAW_MONTHLY / 'race' / f'{ym}.zip', 'race')
            D = con.execute("SELECT MIN(date) FROM races WHERE venue='大井' AND date>='20261010'").fetchone()[0]
            full = F.build_feature_table(con, target_venues=['大井'], only_dates=[D])
            self.assertGreater(len(full), 50)
            # 取消馬は事前に分かるとみなして削除、D以降の結果を消し、D翌日以降の行を削除
            con.execute("DELETE FROM entries WHERE date=? AND finish IS NULL AND time_sec IS NULL", (D,))
            con.execute("DELETE FROM entries WHERE date>?", (D,))
            con.execute("DELETE FROM races WHERE date>?", (D,))
            con.execute("UPDATE entries SET finish=NULL, finish_raw=NULL, time_sec=NULL, margin=NULL, last3f=NULL, popularity=NULL WHERE date=?", (D,))
            con.execute("UPDATE races SET corner_orders='', last3f=NULL WHERE date=?", (D,))
            con.commit()
            cut = F.build_feature_table(con, target_venues=['大井'], only_dates=[D])
            full = full[full['started']].sort_values(['race_id', 'horse_no']).reset_index(drop=True)
            cut = cut.sort_values(['race_id', 'horse_no']).reset_index(drop=True)
            self.assertEqual(len(full), len(cut))
            for c in F.FEATURES_V2:
                a, b = full[c].astype(float).to_numpy(), cut[c].astype(float).to_numpy()
                same = np.isclose(a, b, equal_nan=True)
                self.assertTrue(same.all(), f'{c} differs: {a[~same][:5]} vs {b[~same][:5]}')
        finally:
            shutil.rmtree(tmp)


if __name__ == '__main__':
    unittest.main()
