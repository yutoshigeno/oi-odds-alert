"""年単位ウォークフォワード検証（オッズ不要の指標で長期安定性を見る）。

各テスト年Yについて: 学習=2016-01〜(Y-1)-06, 早期終了+温度校正=(Y-1)-07〜(Y-1)-12, テスト=Y年。
全頭オッズは2026/03以降しか無いため、ここでは
  - 的中率・log loss・疑似R2 (市場=人気ベースラインとの比較)
  - 「モデル1番手を毎レース購入」「モデル1番手かつ確定人気k番人気以下」の単勝回収率
    （払戻金は全期間あり。選択に確定人気を使うため楽観的）
を年別に出す。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import config, features, model as M  # noqa: E402
import run_experiment as RX  # noqa: E402


def roi(b):
    return {'n': int(len(b)), 'hit': float((b['payout'] > 0).mean()) if len(b) else np.nan,
            'roi': float(b['payout'].sum() / (100 * len(b))) if len(b) else np.nan}


def main():
    df = M.usable(pd.read_parquet(RX.FEAT_CACHE))
    years = [int(a) for a in sys.argv[1:]] or list(range(2018, 2027))
    out = []
    for Y in years:
        tr = df[(df['date'] >= '20160101') & (df['date'] <= f'{Y-1}0630')]
        va = df[(df['date'] >= f'{Y-1}0701') & (df['date'] <= f'{Y-1}1231')]
        te = df[(df['date'] >= f'{Y}0101') & (df['date'] <= f'{Y}1231') & (df['venue'] == config.TARGET_VENUE)]
        if te.empty or tr.empty:
            continue
        m = M.ScoreModel('lgb_bin', features.FEATURES).fit(tr, va).calibrate(va)
        te = te.copy()
        te['p'] = m.predict_proba(te)
        r = {'year': Y, 'model': M.evaluate(te['p'].to_numpy(), te)}
        tr_oi = tr[tr['venue'] == config.TARGET_VENUE]
        r['popularity'] = M.evaluate(RX.popularity_baseline(tr_oi, te), te)
        top = te.loc[te.groupby('race_id')['p'].idxmax()]
        fav = te[te['popularity'] == 1]
        r['roi_model_top1'] = roi(top)
        r['roi_favorite'] = roi(fav)
        for k in (2, 3, 4):
            r[f'roi_model_top1_pop>={k}'] = roi(top[top['popularity'] >= k])
        r['roi_model_top1_p>=0.4'] = roi(top[top['p'] >= 0.4])
        out.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    (config.REPORTS / 'walk_forward.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
