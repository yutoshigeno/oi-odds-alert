"""当日のリアルタイム予想・仮想購入・結果集計。

安全設計:
- 公式当日ファイルは 125 秒以上の間隔でのみ取得（公式FAQ: 2分に1回が上限）。
- オッズには公式ファイル名の生成時刻(published_at)と取得時刻(fetched_at)を記録。
- オッズの生成時刻が古い / 全頭のオッズが揃わない / 逆数合計が異常 → 購入候補を出さない。
- 実際の馬券購入は一切行わない（仮想購入のみ記録）。
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import config, features, ingest, model as M, backtest as B, notify

STATE = config.DATA / 'state'
ODDS_MAX_AGE_MIN = 6.0        # 判断に使うオッズの最大経過時間
FINAL_WINDOW = (2.0, 7.0)     # 発走何分前に最終判断するか (min, max)
PRE_WINDOW = (12.0, 25.0)     # 事前予想


def now_jst():
    return datetime.now(config.TZ)


# ---------------------------------------------------------------- polite fetch
class DailyFetcher:
    def __init__(self, min_interval=config.DAILY_MIN_INTERVAL_SEC):
        self.min_interval = min_interval
        self.path = STATE / 'fetch_state.json'
        STATE.mkdir(parents=True, exist_ok=True)

    def _state(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def fetch(self, kind: str, local_file=None):
        """kind: 'race' | 'odds'. 戻り値 (bytes, published_at, fetched_at)。間隔不足なら None。"""
        st = self._state()
        last = st.get(kind, 0)
        if local_file is None and time.time() - last < self.min_interval:
            return None
        if local_file:
            data, disp = open(local_file, 'rb').read(), str(local_file)
        else:
            url = f"{config.NAR_BASE}{'Race' if kind == 'race' else 'Odds'}DataDownload?type=daily"
            req = urllib.request.Request(url, headers={'User-Agent': config.USER_AGENT})
            st[kind] = time.time()
            self.path.write_text(json.dumps(st))
            with urllib.request.urlopen(req, timeout=60) as res:
                data = res.read(100 * 1024 * 1024)
                disp = res.headers.get('Content-Disposition', '')
        if data[:2] != b'PK':
            raise ValueError(f'{kind}: ZIPではない応答')
        m = re.search(r'(20\d{6})_(\d{9,11})_(?:race|odds)\.zip', disp)
        published = datetime.fromtimestamp(int(m.group(2)), config.TZ) if m else None
        fetched = now_jst()
        if published and not local_file:
            d = config.RAW_DAILY / published.strftime('%Y%m%d')
            d.mkdir(parents=True, exist_ok=True)
            (d / f'{kind}_{int(published.timestamp())}.zip').write_bytes(data)
        return data, published, fetched


# ---------------------------------------------------------------- DB
LIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS vbets (
  race_id TEXT, horse_no INTEGER, date TEXT, venue TEXT, race_no INTEGER, post_time TEXT,
  horse_name TEXT, decided_at TEXT, odds REAL, odds_published_at TEXT, p REAL, ev REAL,
  idx REAL, spread REAL, model_tag TEXT, rule TEXT, stake INTEGER,
  status TEXT, finish REAL, payout REAL, settled_at TEXT,
  PRIMARY KEY (race_id, horse_no));
CREATE TABLE IF NOT EXISTS pred_log (
  race_id TEXT, horse_no INTEGER, run_at TEXT, phase TEXT, p REAL, idx REAL, odds REAL,
  odds_published_at TEXT, ev REAL, model_tag TEXT);
CREATE TABLE IF NOT EXISTS decision_log (
  race_id TEXT, run_at TEXT, phase TEXT, decision TEXT, reason TEXT);
"""


def connect():
    con = ingest.connect()
    con.executescript(LIVE_SCHEMA)
    return con


def ingest_daily_race(con, data: bytes) -> int:
    t = ingest.read_zip(data)
    n = 0
    if 'racelist' in t:
        r = ingest.norm_races(t['racelist']); ingest.upsert(con, 'races', r, ['race_id']); n += len(r)
    if 'horselist' in t:
        e = ingest.norm_entries(t['horselist']); ingest.upsert(con, 'entries', e, ['race_id', 'horse_no']); n += len(e)
    if 'payback' in t:
        p = ingest.norm_payouts(t['payback']); ingest.upsert(con, 'payouts', p, ['race_id', 'win_no']); n += len(p)
    con.commit()
    return n


def ingest_daily_odds(con, data: bytes, published, fetched) -> int:
    t = ingest.read_zip(data)
    if 'odds' not in t:
        return 0
    o = ingest.norm_win_odds(t['odds'])
    o = o[o['venue'] == config.TARGET_VENUE]
    pub = published.isoformat() if published else None
    rows = [(r.race_id, int(r.horse_no), float(r.odds) if pd.notna(r.odds) else None,
             float(r.odds_pop) if pd.notna(r.odds_pop) else None, pub, fetched.isoformat())
            for r in o.itertuples()]
    con.executemany('INSERT OR REPLACE INTO odds_snap VALUES (?,?,?,?,?,?)', rows)
    con.commit()
    return len(rows)


def latest_odds(con, race_id: str) -> pd.DataFrame:
    return pd.read_sql("""SELECT * FROM odds_snap WHERE race_id=? AND published_at =
                          (SELECT MAX(published_at) FROM odds_snap WHERE race_id=?)""", con, params=(race_id, race_id))


# ---------------------------------------------------------------- prediction
LIVE_HISTORY_YEARS = 5


def prepare_day(con, date: str, history_years=LIVE_HISTORY_YEARS) -> pd.DataFrame:
    """当日の大井レースの特徴量を作る。メモリ節約のため直近 history_years 年の履歴のみ使用
    （全履歴版との予測差は EXPERIMENTS.md に記録）。"""
    start = f'{int(date[:4]) - history_years}{date[4:]}'
    df = features.build_feature_table(con, target_venues=[config.TARGET_VENUE], only_dates=[date], date_from=start)
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / f'features_{date}.parquet'
    df.to_parquet(path)
    return df


def predict(day: pd.DataFrame, bundle: dict, scratched: set[tuple[str, int]] | None = None) -> pd.DataFrame:
    d = day.copy()
    if scratched:
        sc = np.array([(r, int(h)) in scratched for r, h in zip(d['race_id'], d['horse_no'])])
        d.loc[sc, 'started'] = False
    d = d[d['started']].copy()
    d['n_start'] = d.groupby('race_id')['horse_no'].transform('size')
    d = features.add_race_relative(d)
    ens = bundle['ensemble']
    d['p'] = ens.predict_proba(d)
    d['spread'] = ens.member_spread(d)
    d['idx'] = M.strength_index(d['p'].to_numpy(), d['n_start'].to_numpy(), bundle['strength_ref'])
    d['pred_rank'] = d.groupby('race_id')['p'].rank(ascending=False, method='first').astype(int)
    return d


def reasons_and_risks(row: pd.Series, race: pd.DataFrame) -> tuple[list[str], list[str]]:
    rs, rk = [], []
    def rank_of(col, asc=False):
        return int(race[col].rank(ascending=asc, method='min').loc[row.name]) if pd.notna(row.get(col)) else None
    for col, name, asc in (('h_fig_avg3', 'スピード指数(近3走平均)', False), ('elo_pre', '対戦成績レーティング', False),
                           ('j_win_rate', '騎手の直近1年勝率', False), ('h_fpct_avg3', '近3走の着順', True)):
        r = rank_of(col, asc)
        if r is not None and r <= 2:
            rs.append(f'{name}がメンバー中{r}位')
    if row.get('h_class_diff', 0) and row['h_class_diff'] < -0.5:
        rs.append('前走より格下のクラス')
    if row.get('h_n_runs', 0) == 0:
        rk.append('地方での出走歴なし(データ不足)')
    elif row.get('h_n_runs', 0) <= 2:
        rk.append(f"地方での出走歴が少ない({int(row['h_n_runs'])}走)")
    if row.get('h_transfer_like', 0) == 1:
        rk.append('移籍・転入初期の可能性')
    if pd.notna(row.get('h_days_since')) and row['h_days_since'] >= 90:
        rk.append(f"休養明け({int(row['h_days_since'])}日ぶり)")
    if pd.notna(row.get('body_weight_diff')) and abs(row['body_weight_diff']) >= 10:
        rk.append(f"馬体重の大幅増減({int(row['body_weight_diff']):+d}kg)")
    if pd.isna(row.get('body_weight')):
        rk.append('馬体重未発表')
    if row.get('spread', 0) > 0.25:
        rk.append('モデル間で評価がばらつく')
    if row.get('field_new_info', 0) >= 0.25:
        rk.append('出走歴の少ない馬が多いレース')
    if row.get('h_class_diff', 0) and row['h_class_diff'] > 0.5:
        rk.append('前走より格上挑戦')
    return rs or ['総合評価に対してオッズが高い'], rk or ['特記事項なし']


def check_odds(od: pd.DataFrame, race: pd.DataFrame, now) -> tuple[bool, str]:
    if od.empty:
        return False, 'オッズ未取得'
    pub = pd.to_datetime(od['published_at'].iloc[0])
    age = (now - pub).total_seconds() / 60 if pd.notna(pub) else 1e9
    if age > ODDS_MAX_AGE_MIN:
        return False, f'オッズが古い({age:.1f}分前生成)'
    od = od[od['odds'].notna() & (od['odds'] > 0)]
    missing = set(race['horse_no'].astype(int)) - set(od['horse_no'].astype(int))
    if missing:
        return False, f'オッズ欠落(馬番{sorted(missing)})'
    s = (1 / od['odds']).sum()
    if not 1.05 <= s <= 1.6:
        return False, f'オッズ逆数合計が異常({s:.2f})'
    return True, f'オッズ生成{pub.strftime("%H:%M:%S")} ({age:.1f}分前)'


def decide_race(con, race: pd.DataFrame, bundle: dict, phase: str, now) -> dict:
    rid = race['race_id'].iloc[0]
    od = latest_odds(con, rid)
    ok, why = check_odds(od, race, now)
    run_at = now.isoformat()
    out = {'race_id': rid, 'phase': phase, 'ok': ok, 'why': why, 'bets': []}
    if not ok:
        con.execute('INSERT INTO decision_log VALUES (?,?,?,?,?)', (rid, run_at, phase, 'skip', why)); con.commit()
        return out
    r = race.merge(od[['horse_no', 'odds', 'published_at']], on='horse_no', how='left', suffixes=('_final', ''))
    r.index = race.index
    r['ev'] = r['p'] * r['odds']
    con.executemany('INSERT INTO pred_log VALUES (?,?,?,?,?,?,?,?,?,?)',
                    [(rid, int(x.horse_no), run_at, phase, float(x.p), float(x.idx), float(x.odds), x.published_at,
                      float(x.ev), bundle['tag']) for x in r.itertuples()])
    rule = B.Rule(**{k: bundle['rule'][k] for k in B.Rule().__dict__})
    if bundle['rule'].get('pcol') == 'p_blend':
        wb = bundle['blend_weights']
        s = wb[0] * np.log(r['p']) + wb[1] * np.log(B.market_prob(r))
        r['p_blend'] = M.race_softmax(s.to_numpy(), r['race_id'].to_numpy())
    bets = B.select_bets(r, rule, bundle['rule'].get('pcol', 'p'))
    out['race'] = r
    out['bets'] = [b for _, b in bets.iterrows()]
    con.execute('INSERT INTO decision_log VALUES (?,?,?,?,?)',
                (rid, run_at, phase, 'bet' if len(bets) else 'pass', why if len(bets) else f'{why}; 条件該当なし'))
    con.commit()
    return out


def format_message(res: dict, bundle: dict, phase: str) -> str:
    r = res['race']
    head = r.iloc[0]
    pt = f"{head['post_time'][:2]}:{head['post_time'][2:]}"
    lines = [f"🏇 {head['date'][:4]}/{head['date'][4:6]}/{head['date'][6:]} 大井 {int(head['race_no'])}R {pt}発走｜{'最終' if phase == 'final' else '事前'}判定（仮想購入・実購入なし）",
             f"{head.get('race_name', '')}"]
    for b in res['bets']:
        rs, rk = reasons_and_risks(b, r)
        pub = pd.to_datetime(b['published_at']).strftime('%H:%M:%S')
        lines += [f"◎ {int(b['horse_no'])}番 {b['horse_name']}",
                  f"  AI推定勝率 {b['p']*100:.1f}%" + (f"（市場補正後 {b['p_used']*100:.1f}%）" if abs(b['p_used'] - b['p']) > 0.0005 else '')
                  + f" / AI評価指数 {b['idx']:.0f} / 予測順位 {int(b['pred_rank'])}位",
                  f"  単勝 {b['odds']:.1f}倍 (オッズ生成 {pub}) / 期待払戻倍率 {b['ev']:.2f}",
                  f"  推奨理由: {'、'.join(rs)}", f"  不安要素: {'、'.join(rk)}"]
    top = r.sort_values('p', ascending=False).head(3)
    lines.append('AI上位: ' + ' / '.join(f"{int(x.horse_no)}番 {x.p*100:.0f}%({x.odds:.1f}倍)" for x in top.itertuples()))
    lines.append(f"モデル {bundle['tag']}｜{bundle.get('status_note', '購入条件は検証段階')}")
    lines.append('※確率は推定値で、利益を保証しません。実際の購入は行っていません。')
    return '\n'.join(lines)


def record_bets(con, res: dict, bundle: dict, now, stake=100):
    for b in res['bets']:
        con.execute("""INSERT OR IGNORE INTO vbets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (b['race_id'], int(b['horse_no']), b['date'], b['venue'], int(b['race_no']), b['post_time'],
                     b['horse_name'], now.isoformat(), float(b['odds']), b['published_at'], float(b['p_used']),
                     float(b['ev']), float(b['idx']), float(b['spread']), bundle['tag'],
                     json.dumps(bundle['rule'], ensure_ascii=False, default=str), stake, 'open', None, None, None))
    con.commit()


# ---------------------------------------------------------------- settlement
def settle(con, now=None) -> list[dict]:
    now = now or now_jst()
    open_ = pd.read_sql("SELECT * FROM vbets WHERE status='open'", con)
    done = []
    for b in open_.itertuples():
        res = con.execute('SELECT finish, finish_raw FROM entries WHERE race_id=? AND horse_no=?', (b.race_id, b.horse_no)).fetchone()
        pays = con.execute('SELECT win_no, win_pay FROM payouts WHERE race_id=?', (b.race_id,)).fetchall()
        if not pays:
            continue  # 未確定
        finish = res[0] if res else None
        pay = sum(p for n, p in pays if int(n) == int(b.horse_no))
        status = 'settled'
        if finish is None:
            status, pay = 'refund', 100.0  # 取消・除外は返還
        payout = pay / 100 * b.stake
        con.execute('UPDATE vbets SET status=?, finish=?, payout=?, settled_at=? WHERE race_id=? AND horse_no=?',
                    (status, finish, payout, now.isoformat(), b.race_id, b.horse_no))
        done.append({'race_id': b.race_id, 'horse_no': b.horse_no, 'horse_name': b.horse_name, 'finish': finish,
                     'payout': payout, 'stake': b.stake, 'odds': b.odds, 'race_no': b.race_no})
    con.commit()
    return done


def performance(con) -> dict:
    v = pd.read_sql("SELECT * FROM vbets WHERE status IN ('settled','refund')", con)
    if v.empty:
        return {'n': 0}
    st, ret = v['stake'].sum(), v['payout'].sum()
    return {'n': int(len(v)), 'hits': int((v['finish'] == 1).sum()), 'stake': float(st), 'return': float(ret),
            'roi': float(ret / st), 'profit': float(ret - st)}


def format_results(done: list[dict], perf: dict, date: str) -> str:
    lines = [f'📊 {date[:4]}/{date[4:6]}/{date[6:]} 大井 仮想購入の結果']
    for d in done:
        f = '取消' if d['finish'] is None else f"{int(d['finish'])}着"
        lines.append(f"{d['race_no']}R {d['horse_no']}番 {d['horse_name']}: {f} 払戻 {d['payout']:.0f}円 / 購入 {d['stake']}円")
    if perf.get('n'):
        lines.append(f"累計: {perf['n']}点 的中{perf['hits']} 投資{perf['stake']:.0f}円 回収{perf['return']:.0f}円 回収率{perf['roi']*100:.1f}%")
    return '\n'.join(lines)
