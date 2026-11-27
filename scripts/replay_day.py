"""過去の開催日でリアルタイム処理一式(判定→仮想購入→通知文→精算)を再生する動作確認ツール。

注意: 過去の時系列オッズは保存されていないため、「確定オッズ」を発走4分前の値とみなして再生する。
      したがって成績は楽観的であり、システム動作確認用（成績評価には使わない）。
  python scripts/replay_day.py 20261030 --model data/models/current.pkl
"""
import argparse
import sqlite3
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import config, ingest, live, model as M, runner  # noqa: E402


class NoFetch:
    def fetch(self, kind, local_file=None):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('date')
    ap.add_argument('--model', default=str(config.MODELS / 'current.pkl'))
    args = ap.parse_args()
    bundle = M.load(args.model)
    main_con = ingest.connect()
    day = live.prepare_day(main_con, args.date)
    tmp = Path(tempfile.mkdtemp()) / 'replay.db'
    con = sqlite3.connect(tmp)
    con.executescript(ingest.SCHEMA + live.LIVE_SCHEMA)
    for t in ('races', 'entries', 'payouts'):
        df = pd.read_sql(f'SELECT * FROM {t} WHERE date=?', main_con, params=(args.date,))
        df.to_sql(t, con, index=False)
    odds = pd.read_sql('SELECT * FROM odds_final WHERE date=? AND venue=?', main_con, params=(args.date, config.TARGET_VENUE))
    st = {'done': {}, 'results_notified': []}
    live.STATE.mkdir(parents=True, exist_ok=True)
    for r in runner.today_races(con, args.date).itertuples():
        post = runner.post_dt(args.date, r.post_time)
        o = odds[odds['race_id'] == r.race_id]
        pub = (post - timedelta(minutes=4)).isoformat()
        con.executemany('INSERT OR REPLACE INTO odds_snap VALUES (?,?,?,?,?,?)',
                        [(x.race_id, int(x.horse_no), x.odds, x.odds_pop, pub, pub) for x in o.itertuples()])
        con.commit()
        runner.cycle(con, NoFetch(), bundle, st, args.date, day, post - timedelta(minutes=3.5))
    print(live.performance(con))
    print('replay db:', tmp)


if __name__ == '__main__':
    main()
