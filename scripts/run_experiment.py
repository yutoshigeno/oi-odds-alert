"""実験パイプライン: DB構築 → 特徴量 → 複数モデル比較 → 校正 → バックテスト → レポート。

使い方:
  python scripts/run_experiment.py --rebuild-db --rebuild-features
  python scripts/run_experiment.py            # キャッシュ利用
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import config, ingest, features, model as M, backtest as B  # noqa: E402

FEAT_CACHE = config.DATA / 'features.parquet'


def attach_market(con, df):
    odds = pd.read_sql('SELECT race_id, horse_no, odds, odds_pop FROM odds_final', con)
    pay = pd.read_sql('SELECT race_id, win_no AS horse_no, win_pay FROM payouts', con)
    df = df.merge(odds, on=['race_id', 'horse_no'], how='left')
    df = df.merge(pay, on=['race_id', 'horse_no'], how='left')
    df['payout'] = df['win_pay'].fillna(0.0)
    return df


def build(args):
    con = ingest.connect()
    if args.rebuild_db:
        for t in ('races', 'entries', 'payouts', 'odds_final'):
            con.execute(f'DROP TABLE IF EXISTS {t}')
        con.execute('DELETE FROM ingest_log')
        ingest.ingest_all_monthly(con)
    if args.rebuild_features or not FEAT_CACHE.exists():
        t = time.time()
        df = features.build_feature_table(con, target_venues=config.SOUTH_KANTO)
        df = attach_market(con, df)
        keep = list(dict.fromkeys(features.FEATURES_V2 + [
            'race_id', 'date', 'venue', 'race_no', 'horse_no', 'horse_name', 'horse_key', 'jockey', 'trainer',
            'finish', 'win', 'started', 'has_result', 'popularity', 'odds', 'odds_pop', 'payout', 'race_name',
            'class_code', 'post_time', 'field_size']))
        FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        df[keep].to_parquet(FEAT_CACHE)
        print('features built', df.shape, round(time.time() - t), 's', flush=True)
    return con, pd.read_parquet(FEAT_CACHE)


def popularity_baseline(tr, d):
    """人気順の過去実績勝率（確定人気=市場情報）。比較用。"""
    rate = tr.groupby(tr['popularity'].clip(upper=14))['win'].mean()
    s = np.log(d['popularity'].clip(upper=14).map(rate).fillna(rate.min()).clip(1e-4))
    return M.race_softmax(s.to_numpy(), d['race_id'].to_numpy())


def simple_form_baseline(d):
    """単純な過去成績: 公式通算勝率+複勝率の対数をスコアにしたもの。"""
    s = np.log(d['rec_win_rate']) + np.log(d['rec_top3_rate'])
    return M.race_softmax(s.fillna(s.min()).to_numpy(), d['race_id'].to_numpy())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild-db', action='store_true')
    ap.add_argument('--rebuild-features', action='store_true')
    ap.add_argument('--train-scope', default='south_kanto', choices=['south_kanto', 'oi'])
    ap.add_argument('--models', default='lgb_bin,lgb_rank,xgb_bin,cat_bin,clogit')
    ap.add_argument('--feature-set', default='v1', choices=['v1', 'v2'], help='v1=市場情報なし, v2=+過去走の人気')
    ap.add_argument('--tag', default=datetime.now(config.TZ).strftime('%Y%m%d_%H%M'))
    ap.add_argument('--splits', help='JSON {name:[from,to]} で期間を上書き（再学習用）')
    args = ap.parse_args(argv)
    if args.splits:
        M.SPLITS.update({k: tuple(v) for k, v in json.loads(args.splits).items()})
    con, df = build(args)
    df = M.usable(df)
    scope = df if args.train_scope == 'south_kanto' else df[df['venue'] == config.TARGET_VENUE]
    tr, va = M.split(scope, 'train'), M.split(scope, 'valid')
    ca = M.split(scope, 'calib')
    oi = df[df['venue'] == config.TARGET_VENUE]
    evals = {k: M.split(oi, k) for k in ('valid', 'calib', 'tune', 'test')}
    print('rows train/valid/calib', len(tr), len(va), len(ca), {k: v['race_id'].nunique() for k, v in evals.items()}, flush=True)

    report = {'tag': args.tag, 'train_scope': args.train_scope, 'splits': M.SPLITS,
              'n_rows': {'train': len(tr), 'valid': len(va), 'calib': len(ca)}, 'metrics': {}}
    members = []
    feats = features.FEATURES if args.feature_set == 'v1' else features.FEATURES_V2
    report['feature_set'] = args.feature_set
    for kind in args.models.split(','):
        t = time.time()
        fl = feats
        m = M.ScoreModel(kind, fl).fit(tr, va).calibrate(ca)
        members.append(m)
        report['metrics'][kind] = {k: M.evaluate(m.predict_proba(v), v) for k, v in evals.items()}
        report['metrics'][kind]['T'] = m.T
        print(kind, round(time.time() - t), 's', json.dumps(report['metrics'][kind]['test'], ensure_ascii=False), flush=True)

    ens = M.Ensemble([m for m in members if m.kind != 'clogit'] or members).calibrate(ca)
    report['metrics']['ensemble'] = {k: M.evaluate(ens.predict_proba(v), v) for k, v in evals.items()}
    print('ensemble', json.dumps(report['metrics']['ensemble']['test'], ensure_ascii=False), flush=True)

    # ベースライン
    trn_oi = M.split(oi, 'train')
    report['metrics']['base_uniform'] = {k: M.evaluate(1 / v.groupby('race_id')['win'].transform('size').to_numpy(), v) for k, v in evals.items()}
    report['metrics']['base_popularity(market)'] = {k: M.evaluate(popularity_baseline(trn_oi, v), v) for k, v in evals.items()}
    report['metrics']['base_simple_form'] = {k: M.evaluate(simple_form_baseline(v), v) for k, v in evals.items()}
    mk = {}
    for k in ('tune', 'test'):
        v = evals[k]
        v = v[v.groupby('race_id')['odds'].transform(lambda x: x.notna().all())]
        mk[k] = M.evaluate(B.market_prob(v), v)
        mk[k + '_model_same_races'] = M.evaluate(ens.predict_proba(v), v)
    report['metrics']['base_final_odds(market)'] = mk

    # ---- 予測列を付与
    pred = {}
    for k, v in evals.items():
        v = v.copy()
        v['p'] = ens.predict_proba(v)
        v['spread'] = ens.member_spread(v)
        pred[k] = v
    ref = np.log(np.clip(pred['calib']['p'] * pred['calib']['n_start'], 1e-9, None)).to_numpy()

    # ---- Benter型ブレンド (モデル × 市場) を tune 期間の確定オッズで当てはめ
    def blend_fit(v):
        v = v[v['odds'].notna()].copy()
        v = v[v.groupby('race_id')['odds'].transform('size') == v.groupby('race_id')['win'].transform('size')]
        lm, lk = np.log(v['p']), np.log(B.market_prob(v))
        from scipy.optimize import minimize
        f = lambda w: M.race_logloss(M.race_softmax((w[0] * lm + w[1] * lk).to_numpy(), v['race_id'].to_numpy()), v['win'].to_numpy(), v['race_id'].to_numpy())
        return minimize(f, [0.5, 0.5], method='Nelder-Mead').x
    wb = blend_fit(pred['tune'])
    report['blend_weights(model,market)'] = [float(x) for x in wb]
    for k in ('tune', 'test'):
        v = pred[k]
        v = v[v.groupby('race_id')['odds'].transform(lambda x: x.notna().all())].copy()
        s = wb[0] * np.log(v['p']) + wb[1] * np.log(B.market_prob(v))
        v['p_blend'] = M.race_softmax(s.to_numpy(), v['race_id'].to_numpy())
        report['metrics'].setdefault('blend_model_market', {})[k] = M.evaluate(v['p_blend'].to_numpy(), v)
        pred[k] = pred[k].merge(v[['race_id', 'horse_no', 'p_blend']], on=['race_id', 'horse_no'], how='left')

    # ---- 購入条件の探索 (tune期間のみ) -> test期間に一回だけ適用
    grid = []
    tune = pred['tune']
    n_tune_races = tune['race_id'].nunique()
    for pcol in ('p', 'p_blend'):
        for ev_min in (1.0, 1.1, 1.2, 1.3, 1.5):
            for omin in (1.0, 2.0, 3.0, 5.0):
                for omax in (5.0, 10.0, 20.0, 50.0, 1e9):
                    for shrink in ((0.0, 0.3, 0.6) if pcol == 'p' else (0.0,)):
                        for p_min in (0.0, 0.15, 0.3):
                            if omin >= omax:
                                continue
                            r = B.Rule(ev_min=ev_min, odds_min=omin, odds_max=omax, shrink=shrink, p_min=p_min)
                            bets = B.select_bets(tune, r, pcol)
                            s = B.summarize(bets, n_tune_races, n_boot=300)
                            grid.append({'pcol': pcol, **{k: v for k, v in r.__dict__.items()}, **{k: s.get(k) for k in ('n_bets', 'roi', 'hit_rate', 'roi_ci95', 'roi_ex_top3', 'race_share')}})
    g = pd.DataFrame(grid)
    g.to_csv(config.REPORTS / f'grid_tune_{args.tag}.csv', index=False)
    # 選択基準: 購入数80以上の中で、回収率95%信頼区間の下限が最大のもの（運の良い条件を選ばない）
    g['roi_lo'] = g['roi_ci95'].map(lambda x: x[0] if isinstance(x, list) else np.nan)
    cand = g[g['n_bets'] >= 80].copy()
    if cand.empty:
        cand = g[g['n_bets'] >= 30].copy()
    best = cand.sort_values(['roi_lo', 'roi'], ascending=False).iloc[0].to_dict()
    report['n_rules_searched'] = int(len(g))
    report['chosen_rule'] = best
    rule = B.Rule(**{k: best[k] for k in B.Rule().__dict__})
    res = {}
    for k in ('tune', 'test'):
        v = pred[k]
        bets = B.select_bets(v, rule, best['pcol'])
        res[k] = B.summarize(bets, v['race_id'].nunique())
        res[k]['by_month'] = B.breakdown(bets, 'month').reset_index().astype(str).to_dict('records') if len(bets) else []
        res[k]['by_odds'] = B.breakdown(bets, 'odds_band').reset_index().astype(str).to_dict('records') if len(bets) else []
        res[k]['by_ev'] = B.breakdown(bets, 'ev_band').reset_index().astype(str).to_dict('records') if len(bets) else []
    report['backtest_final_odds'] = res
    # 参考: EV>=1 を全部買う素朴戦略 / 全期間のオッズ帯別校正
    for k in ('tune', 'test'):
        v = pred[k]
        report.setdefault('naive_ev1', {})[k] = B.summarize(B.select_bets(v, B.Rule(ev_min=1.0, max_per_race=99), 'p'), v['race_id'].nunique(), n_boot=500)
        report.setdefault('calibration_by_odds', {})[k] = B.calibration_by_odds(v[v['odds'].notna()]).reset_index().astype(str).to_dict('records')

    # ---- オッズ不要の長期検証: モデル1番手の単勝を毎レース買った場合（年別）
    allp = []
    for k in ('valid', 'calib', 'tune', 'test'):
        allp.append(pred[k])
    ap_ = pd.concat(allp)
    top = ap_.loc[ap_.groupby('race_id')['p'].idxmax()].copy()
    top['odds'] = np.where(top['payout'] > 0, top['payout'] / 100, np.nan)
    top['ev'] = np.nan
    report['top1_every_race'] = B.breakdown(top.assign(odds=top['odds'].fillna(0)), 'month').reset_index().astype(str).to_dict('records')

    # ---- 保存
    bundle = {'ensemble': ens, 'features': feats, 'strength_ref': np.sort(ref), 'rule': best,
              'blend_weights': [float(x) for x in wb], 'tag': args.tag, 'splits': M.SPLITS,
              'trained_at': datetime.now(config.TZ).isoformat(), 'metrics': report['metrics']}
    M.save(bundle, config.MODELS / f'model_{args.tag}.pkl')
    config.REPORTS.mkdir(exist_ok=True)
    for k, v in pred.items():
        v[['race_id', 'date', 'horse_no', 'horse_name', 'p', 'spread', 'odds', 'popularity', 'finish', 'payout'] + (['p_blend'] if 'p_blend' in v else [])].to_parquet(config.DATA / f'pred_{k}_{args.tag}.parquet')
    (config.REPORTS / f'experiment_{args.tag}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ('chosen_rule', 'blend_weights(model,market)')}, ensure_ascii=False, default=str, indent=1))
    print(json.dumps(report['backtest_final_odds'], ensure_ascii=False, default=str)[:3000])
    return report


if __name__ == '__main__':
    main()
