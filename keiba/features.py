"""リークの無い特徴量生成。

原則: あるレース(日付D)の特徴量は、日付D より前に確定した情報 + 発走前に公表される情報
(出馬表・馬体重・公式の発走前成績集計)のみから作る。
オッズ・人気は「オッズ非使用モデル」の特徴量には含めない（評価・比較用に別列で保持）。
"""
from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd

from . import config

GOING_ORD = {'良': 0, '稍重': 1, '重': 2, '不良': 3}
WEATHER_ORD = {'晴': 0, '曇': 1, '小雨': 2, '雨': 3, '小雪': 4, '雪': 5}
SEX_CODE = {'牡': 0, '牝': 1, 'セン': 2, 'セ': 2}


# ---------------------------------------------------------------- loading
ENTRY_COLS = ['race_id', 'venue', 'date', 'race_no', 'horse_no', 'frame', 'horse_name', 'sex', 'age', 'birthdate',
              'jockey', 'jockey_aff', 'apprentice', 'weight_carried', 'trainer', 'trainer_aff', 'body_weight',
              'body_weight_diff'] + [f'{a}_{b}' for a in ('rec_all', 'rec_venue', 'rec_venue_dist', 'rec_jockey')
                                     for b in 'wsto'] + [
              'best_time', 'finish_raw', 'finish', 'time_sec', 'margin', 'last3f', 'popularity',
              'horse_key', 'jockey_key', 'trainer_key']
def load_base(con: sqlite3.Connection, venues=None, date_from='20140101') -> pd.DataFrame:
    """ばんえい以外の全出走データを races と結合して読み込む。"""
    cols = ', '.join('e.' + c for c in ENTRY_COLS)
    q = f"""
    SELECT {cols}, r.post_time, r.race_type, r.race_name, r.surface, r.direction, r.distance,
           r.weather, r.going, r.field_size, r.prize1, r.class_code, r.class_rank,
           r.corner_orders, r.last3f AS race_last3f
    FROM entries e JOIN races r USING (race_id)
    WHERE e.venue <> '帯広ば' AND e.date >= ?
    """
    df = pd.read_sql(q, con, params=(date_from,))
    if venues:
        df = df[df['venue'].isin(venues)]
    df['dt'] = pd.to_datetime(df['date'], format='%Y%m%d')
    df['going_ord'] = df['going'].map(GOING_ORD)
    df['weather_ord'] = df['weather'].map(WEATHER_ORD)
    df['sex_code'] = df['sex'].map(SEX_CODE)
    df = df.sort_values(['dt', 'race_id', 'horse_no']).reset_index(drop=True)
    # 実際に出走した馬 (取消・除外は finish が NaN かつ time も NaN)
    ran = df['finish'].notna() | df['time_sec'].notna()
    has_result = ran.groupby(df['race_id']).transform('any')
    # 結果未確定(当日予測対象)のレースは出馬表の全馬を出走予定として扱う
    df['started'] = np.where(has_result, ran, True)
    df['has_result'] = has_result
    # 出走頭数(実出走)
    df['n_start'] = df.groupby('race_id')['started'].transform('sum')
    df['win'] = (df['finish'] == 1).astype(int)
    return df


# ---------------------------------------------------------------- corner parse
def parse_corner(s: str) -> dict[int, int]:
    """'(10,4),8,(3,6)-7' -> {10:1,4:1,8:3,3:4,6:4,7:6}  (同列は同順位)."""
    pos, out = 1, {}
    for grp in re.finditer(r'\(([^)]*)\)|(\d+)', s or ''):
        nums = [int(x) for x in re.findall(r'\d+', grp.group(0))]
        for n in nums:
            out[n] = pos
        pos += len(nums)
    return out


def add_corner_positions(df: pd.DataFrame) -> pd.DataFrame:
    first, last = {}, {}
    for rid, co in df[['race_id', 'corner_orders']].drop_duplicates('race_id').itertuples(index=False):
        parts = [p for p in (co or '').split('|') if p]
        if parts:
            first[rid] = parse_corner(parts[0])
            last[rid] = parse_corner(parts[-1])
    df['pos_first'] = [first.get(r, {}).get(int(h), np.nan) for r, h in zip(df['race_id'], df['horse_no'])]
    df['pos_last'] = [last.get(r, {}).get(int(h), np.nan) for r, h in zip(df['race_id'], df['horse_no'])]
    denom = (df['n_start'] - 1).clip(lower=1)
    df['pos_first_pct'] = (df['pos_first'] - 1) / denom
    df['pos_last_pct'] = (df['pos_last'] - 1) / denom
    return df


# ---------------------------------------------------------------- speed figure
def add_speed_figures(df: pd.DataFrame) -> pd.DataFrame:
    """基準タイム(当月より前の勝ち時計中央値, 競馬場×距離)と当日馬場差で補正したスピード指数。

    fig = 10 * (基準 - 走破タイム) / 距離km + 当日馬場差  (値が大きいほど速い)。
    基準は「その月より前」のデータのみで算出（リーク防止）。履歴不足の月は NaN。
    """
    df['year'] = df['dt'].dt.year
    df['ym'] = df['date'].str[:6]
    winners = df[(df['finish'] == 1) & df['time_sec'].notna()]
    par_rows, cls_rows = [], []
    for ym in sorted(df['ym'].unique()):
        hist = winners[winners['ym'] < ym]
        hist = hist[hist['dt'] >= pd.Timestamp(ym[:4] + '-' + ym[4:] + '-01') - pd.DateOffset(years=4)]
        if len(hist) < 500:
            continue
        p = hist.groupby(['venue', 'distance'])['time_sec'].agg(['median', 'size']).reset_index()
        p = p[p['size'] >= 8]
        p['ym'] = ym
        par_rows.append(p[['ym', 'venue', 'distance', 'median']])
        h = hist.merge(p[['venue', 'distance', 'median']], on=['venue', 'distance'])
        h['res'] = (h['time_sec'] - h['median']) / h['distance'] * 1000
        c = h.groupby(['venue', 'class_code'])['res'].median().reset_index(name='cls_off')
        c['ym'] = ym
        cls_rows.append(c)
    if not par_rows:
        df['par_time'] = np.nan; df['cls_off'] = 0.0
        df['variant'] = 0.0; df['fig'] = np.nan
        df['l3f_rel'] = (df['last3f'] - df.groupby('race_id')['last3f'].transform('median')).clip(-5, 10)
        return df
    par = pd.concat(par_rows).rename(columns={'median': 'par_time'})
    cls = pd.concat(cls_rows)
    df = df.merge(par, on=['ym', 'venue', 'distance'], how='left')
    df = df.merge(cls, on=['ym', 'venue', 'class_code'], how='left')
    df['cls_off'] = df['cls_off'].fillna(0.0)
    w = df[(df['finish'] == 1) & df['time_sec'].notna() & df['par_time'].notna()].copy()
    w['rres'] = (w['time_sec'] - w['par_time']) / w['distance'] * 1000 - w['cls_off']
    var = w.groupby(['venue', 'date']).agg(variant=('rres', 'median'), nv=('rres', 'size')).reset_index()
    var.loc[var['nv'] < 3, 'variant'] = 0.0
    df = df.merge(var[['venue', 'date', 'variant']], on=['venue', 'date'], how='left')
    df['variant'] = df['variant'].fillna(0.0)
    df['fig'] = 10 * ((df['par_time'] - df['time_sec']) / df['distance'] * 1000 + df['variant'])
    df.loc[df['fig'].abs() > 200, 'fig'] = np.nan  # 異常値(計測欠損など)
    # 上がり3Fのレース内相対値（小さいほど速い）
    med = df.groupby('race_id')['last3f'].transform('median')
    df['l3f_rel'] = (df['last3f'] - med).clip(-5, 10)
    return df.sort_values(['dt', 'race_id', 'horse_no']).reset_index(drop=True)


# ---------------------------------------------------------------- Elo rating
def add_elo(df: pd.DataFrame, k=24.0, base=1500.0) -> pd.DataFrame:
    """着順を総当たりの勝敗とみなすElo型レーティング（多頭数版）。

    出走前のレーティング(elo_pre)のみ特徴量に使う。レース後に更新。
    クラス差を反映するため、初出走馬の初期値はクラスランクから与える。
    """
    rating: dict[str, float] = {}
    nrated: dict[str, int] = {}
    pre = np.full(len(df), np.nan)
    npre = np.zeros(len(df))
    idx_by_race = df.groupby('race_id', sort=False).indices
    order = df.drop_duplicates('race_id')[['race_id', 'dt']].sort_values('dt')['race_id']
    keys = df['horse_key'].to_numpy()
    fin = df['finish'].to_numpy()
    started = df['started'].to_numpy()
    crank = df['class_rank'].fillna(3.0).to_numpy()
    for rid in order:
        ix = idx_by_race[rid]
        ix = ix[started[ix]]
        if len(ix) == 0:
            continue
        r = np.array([rating.get(keys[i], base + 40 * (crank[i] - 3)) for i in ix])
        pre[ix] = r
        npre[ix] = [nrated.get(keys[i], 0) for i in ix]
        f = fin[ix]
        ok = ~np.isnan(f)
        if ok.sum() < 2:
            continue
        ii, rr, ff = ix[ok], r[ok], f[ok]
        n = len(ii)
        exp = 1 / (1 + 10 ** ((rr[None, :] - rr[:, None]) / 400))  # i が j に勝つ期待
        act = (ff[:, None] < ff[None, :]).astype(float) + 0.5 * (ff[:, None] == ff[None, :])
        np.fill_diagonal(exp, 0); np.fill_diagonal(act, 0)
        delta = k * (act - exp).sum(axis=1) / (n - 1)
        for j, i in enumerate(ii):
            rating[keys[i]] = rr[j] + delta[j]
            nrated[keys[i]] = nrated.get(keys[i], 0) + 1
    df['elo_pre'] = pre
    df['elo_n'] = npre
    return df


# ---------------------------------------------------------------- horse history
def add_horse_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['horse_key', 'dt', 'race_id']).reset_index(drop=True)
    s = df[df['started']].copy()
    g = s.groupby('horse_key', sort=False)
    s['finish_pct'] = (s['finish'] - 1) / (s['n_start'] - 1).clip(lower=1)
    s['margin_b'] = np.where(s['finish'] == 1, 0.0, s['margin'])
    # 過去走の確定人気(その時点の市場評価)。当該レースのオッズではない。
    s['pop_pct'] = (s['popularity'] - 1) / (s['n_start'] - 1).clip(lower=1)
    s['pop_minus_fin'] = (s['popularity'] - s['finish']) / s['n_start'].clip(lower=1)
    # 着差は前の馬との差なので累積して勝ち馬からの差に変換
    s = s.sort_values(['race_id', 'finish'])
    s['behind'] = s.groupby('race_id')['margin_b'].cumsum().clip(upper=15)
    s = s.sort_values(['horse_key', 'dt', 'race_id'])
    g = s.groupby('horse_key', sort=False)
    sh = lambda col: g[col].shift(1)
    out = pd.DataFrame(index=s.index)
    out['h_n_runs'] = g.cumcount()
    out['h_prev_dt'] = sh('dt')
    out['h_first_dt'] = g['dt'].transform('min')
    for col, nm in (('finish_pct', 'fpct'), ('behind', 'beh'), ('fig', 'fig'), ('l3f_rel', 'l3f'),
                    ('pos_first_pct', 'pos1'), ('pos_last_pct', 'pos4'),
                    ('pop_pct', 'pop'), ('pop_minus_fin', 'pmf')):
        prev = sh(col)
        out[f'h_{nm}_last'] = prev
        roll = prev.groupby(s['horse_key']).rolling(3, min_periods=1)
        out[f'h_{nm}_avg3'] = roll.mean().reset_index(level=0, drop=True)
    pf = sh('fig')
    out['h_fig_max5'] = pf.groupby(s['horse_key']).rolling(5, min_periods=1).max().reset_index(level=0, drop=True)
    out['h_fig_avg5'] = pf.groupby(s['horse_key']).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    out['h_fig_last2'] = g['fig'].shift(2)
    # 距離適性: 今回距離±200m以内だった過去走の指数平均（直近5走中）
    for lo, hi, nm in ((0, 1300, 'sprint'), (1301, 1700, 'mile'), (1701, 9999, 'long')):
        band = s['fig'].where(s['distance'].between(lo, hi))
        out[f'_figband_{nm}'] = band.groupby(s['horse_key']).shift(1).groupby(s['horse_key']).rolling(10, min_periods=1).mean().reset_index(level=0, drop=True)
    out['h_fig_trend'] = out['h_fig_last'] - out['h_fig_avg5']
    out['h_wins'] = g['win'].cumsum() - s['win']
    out['h_top3'] = g['finish'].transform(lambda x: (x <= 3).cumsum().shift(1).fillna(0))
    for col in ('distance', 'venue', 'class_rank', 'prize1', 'weight_carried', 'jockey_key', 'body_weight', 'going_ord'):
        out[f'h_prev_{col}'] = sh(col)
    s['is_target_venue'] = (s['venue'] == config.TARGET_VENUE).astype(int)
    out['h_runs_target_venue'] = g['is_target_venue'].cumsum() - s['is_target_venue']
    # 同距離帯(±100m)での過去最高指数
    df = df.join(out)
    # 取消馬は直近の出走時点の値を前方補完
    df[out.columns] = df.groupby('horse_key')[list(out.columns)].ffill()
    df['h_n_runs'] = df['h_n_runs'].fillna(0)
    df['h_days_since'] = (df['dt'] - df['h_prev_dt']).dt.days
    df['h_days_since_first'] = (df['dt'] - df['h_first_dt']).dt.days
    df['h_win_rate'] = (df['h_wins'] + 0.1) / (df['h_n_runs'] + 1)
    df['h_top3_rate'] = (df['h_top3'] + 0.3) / (df['h_n_runs'] + 1)
    df['h_dist_diff'] = df['distance'] - df['h_prev_distance']
    band = np.select([df['distance'] <= 1300, df['distance'] <= 1700], ['sprint', 'mile'], 'long')
    df['h_fig_distband'] = np.select([band == 'sprint', band == 'mile'], [df['_figband_sprint'], df['_figband_mile']], df['_figband_long'])
    df = df.drop(columns=['_figband_sprint', '_figband_mile', '_figband_long'])
    df['h_class_diff'] = df['class_rank'] - df['h_prev_class_rank']
    df['h_prize_ratio'] = np.log1p(df['prize1']) - np.log1p(df['h_prev_prize1'])
    df['h_weight_diff'] = df['weight_carried'] - df['h_prev_weight_carried']
    df['h_venue_change'] = (df['h_prev_venue'].notna() & (df['h_prev_venue'] != df['venue'])).astype(float)
    df['h_jockey_change'] = (df['h_prev_jockey_key'].notna() & (df['h_prev_jockey_key'] != df['jockey_key'])).astype(float)
    df['h_going_diff'] = df['going_ord'] - df['h_prev_going_ord']
    # 公式通算成績(他団体・JRA・DB期間外を含む) と DB内出走数の差 = DB外出走数
    rec_total = df[['rec_all_w', 'rec_all_s', 'rec_all_t', 'rec_all_o']].sum(axis=1, min_count=4)
    df['rec_total'] = rec_total
    df['h_unseen_runs'] = (rec_total - df['h_n_runs']).clip(lower=0)
    df['h_transfer_like'] = ((df['h_unseen_runs'] >= 3) & (df['h_n_runs'] <= 6)).astype(float)
    df['rec_win_rate'] = (df['rec_all_w'] + 0.1) / (rec_total + 1)
    df['rec_top3_rate'] = (df['rec_all_w'] + df['rec_all_s'] + df['rec_all_t'] + 0.3) / (rec_total + 1)
    vt = df[['rec_venue_w', 'rec_venue_s', 'rec_venue_t', 'rec_venue_o']].sum(axis=1, min_count=4)
    df['rec_venue_runs'] = vt
    df['rec_venue_top3'] = (df['rec_venue_w'] + df['rec_venue_s'] + df['rec_venue_t'] + 0.3) / (vt + 1)
    vdt = df[['rec_venue_dist_w', 'rec_venue_dist_s', 'rec_venue_dist_t', 'rec_venue_dist_o']].sum(axis=1, min_count=4)
    df['rec_vdist_runs'] = vdt
    df['rec_vdist_top3'] = (df['rec_venue_dist_w'] + df['rec_venue_dist_s'] + df['rec_venue_dist_t'] + 0.3) / (vdt + 1)
    jt = df[['rec_jockey_w', 'rec_jockey_s', 'rec_jockey_t', 'rec_jockey_o']].sum(axis=1, min_count=4)
    df['rec_jockey_horse_runs'] = jt
    df['rec_jockey_horse_top3'] = (df['rec_jockey_w'] + df['rec_jockey_s'] + df['rec_jockey_t'] + 0.3) / (jt + 1)
    df['best_time_per_km'] = df['best_time'] / df['distance'] * 1000
    return df.sort_values(['dt', 'race_id', 'horse_no']).reset_index(drop=True)


# ---------------------------------------------------------------- jockey/trainer
def _rolling_person(df: pd.DataFrame, key: str, prefix: str, window_days=365) -> pd.DataFrame:
    """人物(騎手/調教師)の過去window日の成績。当日分は含めない(前日まで)。"""
    s = df[df['started']]
    daily = s.groupby([key, 'dt']).agg(n=('win', 'size'), w=('win', 'sum'),
                                       t3=('finish', lambda x: (x <= 3).sum())).reset_index()
    daily = daily.sort_values([key, 'dt'])
    res = []
    for k, grp in daily.groupby(key, sort=False):
        gi = grp.set_index('dt')[['n', 'w', 't3']]
        r = gi.rolling(f'{window_days}D', closed='left').sum()
        r[key] = k
        res.append(r.reset_index())
    roll = pd.concat(res)
    roll.columns = ['dt', f'{prefix}_n', f'{prefix}_w', f'{prefix}_t3', key]
    df = df.merge(roll, on=[key, 'dt'], how='left')
    n = df[f'{prefix}_n'].fillna(0)
    prior_w, prior_t3 = 0.08, 0.25
    df[f'{prefix}_n'] = n
    df[f'{prefix}_win_rate'] = (df[f'{prefix}_w'].fillna(0) + 20 * prior_w) / (n + 20)
    df[f'{prefix}_top3_rate'] = (df[f'{prefix}_t3'].fillna(0) + 20 * prior_t3) / (n + 20)
    return df.drop(columns=[f'{prefix}_w', f'{prefix}_t3'])


def add_person_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = _rolling_person(df, 'jockey_key', 'j')
    df = _rolling_person(df, 'trainer_key', 't')
    # 騎手×馬のコンビ過去成績（前日まで）
    s = df[df['started']].sort_values(['dt', 'race_id'])
    combo = s['jockey_key'] + '#' + s['horse_key']
    g = s.assign(combo=combo).groupby('combo')
    s = s.assign(jh_n=g.cumcount(), jh_w=g['win'].cumsum() - s['win'])
    df = df.merge(s[['race_id', 'horse_no', 'jh_n', 'jh_w']], on=['race_id', 'horse_no'], how='left')
    df['jh_n'] = df['jh_n'].fillna(0)
    df['jh_win_rate'] = (df['jh_w'].fillna(0) + 0.1) / (df['jh_n'] + 1)
    return df.drop(columns=['jh_w'])


# ---------------------------------------------------------------- race-relative
REL_COLS = ['elo_pre', 'h_fig_distband', 'h_pop_avg3', 'h_fig_avg3', 'h_fig_max5', 'h_fig_last', 'h_fpct_avg3', 'h_beh_avg3',
            'j_win_rate', 't_win_rate', 'rec_top3_rate', 'h_l3f_avg3', 'h_pos1_avg3', 'best_time_per_km']


def add_race_relative(df: pd.DataFrame) -> pd.DataFrame:
    gen = [f'{c}_z' for c in REL_COLS] + [f'{c}_rk' for c in REL_COLS]
    df = df.drop(columns=[c for c in gen if c in df.columns]).copy()
    s = df['started']
    new = {}
    for c in REL_COLS:
        grp = df[c].where(s).groupby(df['race_id'])
        mean, std = grp.transform('mean'), grp.transform('std')
        new[f'{c}_z'] = (df[c] - mean) / std.replace(0, np.nan)
        asc = c in ('h_fpct_avg3', 'h_beh_avg3', 'h_l3f_avg3', 'h_pos1_avg3', 'best_time_per_km', 'h_pop_avg3')
        new[f'{c}_rk'] = grp.rank(ascending=asc, method='average') / df['n_start']
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    df['field_elo_max_other'] = df.groupby('race_id')['elo_pre'].transform('max')
    df['elo_gap_top'] = df['elo_pre'] - df['field_elo_max_other']
    # 展開: 先行型(前半位置が前)の頭数
    front = (df['h_pos1_avg3'] < 0.25).astype(float).where(s)
    df['field_n_front'] = front.groupby(df['race_id']).transform('sum')
    df['field_pos1_mean'] = df['h_pos1_avg3'].where(s).groupby(df['race_id']).transform('mean')
    df['field_new_info'] = (df['h_n_runs'] == 0).astype(float).where(s).groupby(df['race_id']).transform('mean')
    df['horse_no_pct'] = df['horse_no'] / df.groupby('race_id')['horse_no'].transform('max')
    df['month'] = df['dt'].dt.month
    df['post_hour'] = pd.to_numeric(df['post_time'].str[:2], errors='coerce')
    df['log_prize1'] = np.log1p(df['prize1'])
    return df


FEATURES = [
    # レース条件
    # 天候・馬場は発走前の出馬表に無い(当日空欄)ため、学習・本番の不一致を避けて除外
    'distance', 'n_start', 'class_rank', 'log_prize1', 'month', 'post_hour',
    # 出馬表（発走前公表）
    'frame', 'horse_no', 'horse_no_pct', 'sex_code', 'age', 'weight_carried', 'apprentice',
    'body_weight', 'body_weight_diff',
    'rec_total', 'rec_win_rate', 'rec_top3_rate', 'rec_venue_runs', 'rec_venue_top3',
    'rec_vdist_runs', 'rec_vdist_top3', 'rec_jockey_horse_runs', 'rec_jockey_horse_top3', 'best_time_per_km',
    # 過去走
    'h_n_runs', 'h_days_since', 'h_days_since_first', 'h_win_rate', 'h_top3_rate',
    'h_fpct_last', 'h_fpct_avg3', 'h_beh_last', 'h_beh_avg3', 'h_fig_last', 'h_fig_last2', 'h_fig_avg3',
    'h_fig_avg5', 'h_fig_max5', 'h_fig_trend', 'h_l3f_last', 'h_l3f_avg3', 'h_pos1_last', 'h_pos1_avg3',
    'h_pos4_avg3', 'h_dist_diff', 'h_class_diff', 'h_prize_ratio', 'h_weight_diff', 'h_venue_change',
    'h_jockey_change', 'h_runs_target_venue', 'h_unseen_runs', 'h_transfer_like',
    # 相手関係
    'elo_pre', 'elo_n', 'elo_gap_top',
    # 人
    'j_n', 'j_win_rate', 'j_top3_rate', 't_n', 't_win_rate', 't_top3_rate', 'jh_n', 'jh_win_rate',
    # 展開・フィールド
    'field_n_front', 'field_pos1_mean', 'field_new_info',
]
PAST_MARKET = ['h_pop_last', 'h_pop_avg3', 'h_pmf_last', 'h_pmf_avg3', 'h_pop_avg3_z', 'h_pop_avg3_rk']
_REL = [f'{c}_{t}' for c in REL_COLS for t in ('z', 'rk')]
# v1: 市場情報を一切使わない特徴量
FEATURES = FEATURES + ['h_fig_distband'] + [c for c in _REL if not c.startswith('h_pop')]
# v2: v1 + 過去走の人気（過去の市場評価）。当該レースのオッズ・人気は使わない
FEATURES_V2 = FEATURES + PAST_MARKET


def build_feature_table(con, target_venues=config.SOUTH_KANTO, date_from='20140101', only_dates=None) -> pd.DataFrame:
    df = load_base(con, date_from=date_from)
    print('base', df.shape, flush=True)
    df = add_corner_positions(df)
    df = add_speed_figures(df)
    print('fig done', flush=True)
    df = add_elo(df)
    print('elo done', flush=True)
    df = add_horse_history(df)
    print('history done', flush=True)
    df = add_person_stats(df)
    print('person done', flush=True)
    df = add_race_relative(df)
    if target_venues:
        df = df[df['venue'].isin(target_venues)]
    if only_dates:
        df = df[df['date'].isin(only_dates)]
    return df.reset_index(drop=True)
