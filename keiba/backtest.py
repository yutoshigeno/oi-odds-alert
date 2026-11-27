"""単勝の仮想購入バックテストと集計。

注意: 本モジュールの odds 列が「確定オッズ」の場合、購入判断に締切後の情報を使っているため
実際より有利な結果になる(楽観バイアス)。結果には必ず odds_source を併記すること。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

ODDS_BANDS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 1e9]
EV_BANDS = [0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 1e9]


@dataclass
class Rule:
    ev_min: float = 1.0           # 期待払戻倍率 = p × odds の下限
    odds_min: float = 1.0
    odds_max: float = 1e9
    p_min: float = 0.0            # 推定勝率の下限
    max_per_race: int = 1         # 1レースの最大購入点数（EV上位から）
    spread_max: float = 1e9       # モデル間ばらつき（不確実性）上限
    new_info_max: float = 1.0     # 過去走が無い馬の割合（レース単位）上限
    shrink: float = 0.0           # 勝率を市場確率へ縮小する割合（誤差対策）

    def label(self):
        return ' '.join(f'{k}={v}' for k, v in asdict(self).items())


def market_prob(d: pd.DataFrame, col='odds') -> np.ndarray:
    inv = 1 / d[col]
    return (inv / inv.groupby(d['race_id']).transform('sum')).to_numpy()


def select_bets(d: pd.DataFrame, rule: Rule, pcol='p') -> pd.DataFrame:
    d = d[d['odds'].notna() & (d['odds'] > 0)].copy()
    p = d[pcol].to_numpy()
    if rule.shrink > 0:
        p = (1 - rule.shrink) * p + rule.shrink * market_prob(d)
    d['p_used'] = p
    d['ev'] = d['p_used'] * d['odds']
    m = ((d['ev'] >= rule.ev_min) & (d['odds'] >= rule.odds_min) & (d['odds'] <= rule.odds_max)
         & (d['p_used'] >= rule.p_min))
    if 'spread' in d:
        m &= d['spread'] <= rule.spread_max
    if 'field_new_info' in d:
        m &= d['field_new_info'] <= rule.new_info_max
    b = d[m].sort_values(['race_id', 'ev'], ascending=[True, False])
    b = b.groupby('race_id').head(rule.max_per_race)
    return b


def max_drawdown(pnl: np.ndarray) -> float:
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0], cum]))[1:]
    return float((peak - cum).max()) if len(cum) else 0.0


def max_losing_streak(hit: np.ndarray) -> int:
    best = cur = 0
    for h in hit:
        cur = 0 if h else cur + 1
        best = max(best, cur)
    return best


def summarize(bets: pd.DataFrame, n_races_total: int, stake=100, n_boot=2000, seed=0) -> dict:
    """bets: 1行1購入。必須列 race_id, date, odds, ev, payout(的中時の100円当たり払戻, 不的中0)."""
    if bets.empty:
        return {'n_bets': 0, 'roi': np.nan, 'race_share': 0.0}
    b = bets.sort_values(['date', 'race_id'])
    ret = b['payout'].to_numpy() / 100 * stake
    pnl = ret - stake
    hit = ret > 0
    out = {
        'n_bets': int(len(b)),
        'n_races_bet': int(b['race_id'].nunique()),
        'race_share': float(b['race_id'].nunique() / max(n_races_total, 1)),
        'hits': int(hit.sum()),
        'hit_rate': float(hit.mean()),
        'stake_total': float(stake * len(b)),
        'return_total': float(ret.sum()),
        'profit': float(pnl.sum()),
        'roi': float(ret.sum() / (stake * len(b))),
        'max_drawdown': max_drawdown(pnl),
        'max_losing_streak': max_losing_streak(hit),
        'avg_odds': float(b['odds'].mean()),
        'avg_ev': float(b['ev'].mean()),
    }
    # 高配当依存度: 上位の払戻を除いた回収率
    srt = np.sort(ret)[::-1]
    for k in (1, 3):
        if len(b) > k:
            out[f'roi_ex_top{k}'] = float(srt[k:].sum() / (stake * len(b)))
    out['top3_share_of_return'] = float(srt[:3].sum() / max(ret.sum(), 1e-9))
    # レース単位ブートストラップによる回収率95%信頼区間
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({'r': b['race_id'].to_numpy(), 'ret': ret, 'st': stake}).groupby('r').sum()
    R, S = g['ret'].to_numpy(), g['st'].to_numpy()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = R[idx].sum(1) / S[idx].sum(1)
    out['roi_ci95'] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    out['p_roi_gt_1'] = float((boots > 1).mean())
    return out


def breakdown(bets: pd.DataFrame, by: str, stake=100) -> pd.DataFrame:
    b = bets.copy()
    if by == 'odds_band':
        b[by] = pd.cut(b['odds'], ODDS_BANDS, right=False)
    elif by == 'ev_band':
        b[by] = pd.cut(b['ev'], EV_BANDS, right=False)
    elif by == 'month':
        b[by] = b['date'].str[:6]
    elif by == 'year':
        b[by] = b['date'].str[:4]
    g = b.groupby(by, observed=True).agg(n=('payout', 'size'), hits=('payout', lambda x: (x > 0).sum()),
                                         ret=('payout', 'sum'))
    g['roi'] = g['ret'] / (100 * g['n'])
    g['hit_rate'] = g['hits'] / g['n']
    return g[['n', 'hits', 'hit_rate', 'roi']]


def calibration_by_odds(d: pd.DataFrame, pcol='p') -> pd.DataFrame:
    """オッズ帯別: モデル勝率・市場勝率・実勝率・全頭買いの回収率。"""
    x = d[d['odds'].notna()].copy()
    x['p_mkt'] = market_prob(x)
    x['band'] = pd.cut(x['odds'], ODDS_BANDS, right=False)
    g = x.groupby('band', observed=True).agg(n=('win', 'size'), p_model=(pcol, 'mean'), p_market=('p_mkt', 'mean'),
                                             actual=('win', 'mean'), ret=('payout', 'sum'))
    g['roi_all'] = g['ret'] / (100 * g['n'])
    return g.drop(columns='ret')
