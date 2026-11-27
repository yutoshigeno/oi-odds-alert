"""再学習と新旧モデル比較。新モデルが直近ホールドアウトで現行モデルより良い場合のみ採用。

  python scripts/retrain.py            # 比較のみ(採用しない)
  python scripts/retrain.py --promote  # 条件を満たせば current.pkl を更新

ホールドアウト = DB内の最新結果日から遡る60日。新旧どちらもこの期間を学習に使っていない状態で比較する。
採用条件: レース単位log loss が現行より小さい、かつ 1着的中率が現行より 1%pt 以上悪化しない。
"""
import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import config, ingest, model as M  # noqa: E402
import run_experiment as RX  # noqa: E402


def d(x):
    return x.strftime('%Y%m%d')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--promote', action='store_true')
    ap.add_argument('--holdout-days', type=int, default=60)
    ap.add_argument('--feature-set', default='v2', choices=['v1', 'v2'])
    args = ap.parse_args()
    con = ingest.connect()
    last = con.execute("SELECT MAX(date) FROM entries WHERE venue=? AND finish IS NOT NULL", (config.TARGET_VENUE,)).fetchone()[0]
    end = datetime.strptime(last, '%Y%m%d')
    h0 = end - timedelta(days=args.holdout_days - 1)
    t0 = h0 - timedelta(days=90); c0 = t0 - timedelta(days=150); v0 = c0 - timedelta(days=180)
    splits = {'train': ['20160101', d(v0 - timedelta(days=1))], 'valid': [d(v0), d(c0 - timedelta(days=1))],
              'calib': [d(c0), d(t0 - timedelta(days=1))], 'tune': [d(t0), d(h0 - timedelta(days=1))],
              'test': [d(h0), last]}
    tag = 'rt_' + datetime.now(config.TZ).strftime('%Y%m%d_%H%M')
    rep = RX.main(['--rebuild-features', '--feature-set', args.feature_set, '--splits', json.dumps(splits), '--tag', tag])
    new = rep['metrics']['ensemble']['test']
    cur_path = config.MODELS / 'current.pkl'
    decision = {'tag': tag, 'splits': splits, 'new': new, 'at': datetime.now(config.TZ).isoformat()}
    if cur_path.exists():
        cur = M.load(cur_path)
        df = M.usable(pd.read_parquet(RX.FEAT_CACHE))
        ho = df[(df['venue'] == config.TARGET_VENUE) & (df['date'] >= splits['test'][0]) & (df['date'] <= splits['test'][1])]
        cur_train_end = cur['splits']['calib'][1]
        decision['current_tag'] = cur['tag']
        decision['current_fair'] = cur_train_end < splits['test'][0]
        try:
            decision['current'] = M.evaluate(cur['ensemble'].predict_proba(ho), ho)
        except Exception as exc:  # 特徴量の変更などで評価不能
            decision['current'] = None; decision['current_error'] = repr(exc)
        better = (decision['current'] is None or
                  (new['logloss'] < decision['current']['logloss'] and new['top1_hit'] >= decision['current']['top1_hit'] - 0.01))
    else:
        better = True
    decision['promote'] = bool(better)
    if args.promote and better:
        shutil.copy(config.MODELS / f'model_{tag}.pkl', cur_path)
        decision['promoted'] = True
    with (config.MODELS / 'registry.jsonl').open('a') as f:
        f.write(json.dumps(decision, ensure_ascii=False, default=str) + '\n')
    print(json.dumps(decision, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
