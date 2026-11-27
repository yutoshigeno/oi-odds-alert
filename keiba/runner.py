"""開催日の常駐ランナー: 取得 → 予想 → 判定 → (通知) → 結果集計 を発走時刻に合わせて回す。

  python -m keiba.runner --model data/models/current.pkl          # 本番(通知はNOTIFY_ENABLED=1の時のみ)
  python -m keiba.runner --once                                  # 1サイクルだけ

途中で落ちても state/run_YYYYMMDD.json により二重購入・二重通知しない。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timedelta

import pandas as pd

from . import config, live, model as M, notify


def load_state(date):
    p = live.STATE / f'run_{date}.json'
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {'done': {}, 'results_notified': []}


def save_state(date, st):
    p = live.STATE / f'run_{date}.json'
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1)); tmp.replace(p)


def today_races(con, date):
    return pd.read_sql("SELECT race_id, race_no, post_time FROM races WHERE venue=? AND date=? ORDER BY race_no",
                       con, params=(config.TARGET_VENUE, date))


def post_dt(date, hhmm):
    return datetime.strptime(date + hhmm, '%Y%m%d%H%M').replace(tzinfo=config.TZ)


def refresh_entries(con, day: pd.DataFrame) -> pd.DataFrame:
    """前日準備した特徴量に、当日発表の馬体重・騎手変更を上書きする。"""
    e = pd.read_sql('SELECT race_id, horse_no, body_weight, body_weight_diff, jockey, finish_raw FROM entries WHERE date=?',
                    con, params=(day['date'].iloc[0],))
    d = day.drop(columns=['body_weight', 'body_weight_diff']).merge(
        e[['race_id', 'horse_no', 'body_weight', 'body_weight_diff', 'jockey']].rename(columns={'jockey': 'jockey_now'}),
        on=['race_id', 'horse_no'], how='left')
    d['jockey_changed_today'] = d['jockey_now'].notna() & (d['jockey_now'] != d['jockey'])
    return d


def scratched_from_odds(con, race_ids) -> set:
    out = set()
    for rid in race_ids:
        od = live.latest_odds(con, rid)
        if od.empty:
            continue
        valid = od[od['odds'].notna() & (od['odds'] > 0)]
        if len(valid) >= 3:
            for h in set(od['horse_no']) - set(valid['horse_no']):
                out.add((rid, int(h)))
    return out


def cycle(con, fetcher, bundle, st, date, day, now, *, local=None, verbose=True):
    """1サイクル。戻り値: 更新後の day(特徴量)。"""
    got = fetcher.fetch('odds', local_file=(local or {}).get('odds'))
    if got:
        n = live.ingest_daily_odds(con, *got)
        verbose and print(f'{now:%H:%M:%S} odds {n}行 生成={got[1]}', flush=True)
    races = today_races(con, date)
    for r in races.itertuples():
        m = (post_dt(date, r.post_time) - now).total_seconds() / 60
        for phase, (lo, hi) in (('pre', live.PRE_WINDOW), ('final', live.FINAL_WINDOW)):
            key = f'{r.race_id}:{phase}'
            if key in st['done'] or not lo <= m <= hi:
                continue
            day2 = refresh_entries(con, day)
            sc = scratched_from_odds(con, [r.race_id])
            pred = live.predict(day2[day2['race_id'] == r.race_id], bundle, sc)
            if pred.empty:
                continue
            res = live.decide_race(con, pred, bundle, phase, now)
            st['done'][key] = {'at': now.isoformat(), 'ok': res['ok'], 'why': res['why'], 'n_bets': len(res['bets'])}
            verbose and print(f'{r.race_no}R {phase}: {res["why"]} bets={len(res["bets"])}', flush=True)
            if phase == 'final' and res['bets']:
                live.record_bets(con, res, bundle, now)
                notify.send(live.format_message(res, bundle, phase))
            save_state(date, st)
    done = live.settle(con, now)
    if done:
        notify.send(live.format_results(done, live.performance(con), date))
    return day


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(config.MODELS / 'current.pkl'))
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--date')
    ap.add_argument('--tick', type=int, default=30)
    args = ap.parse_args()
    bundle = M.load(args.model)
    con = live.connect()
    fetcher = live.DailyFetcher()
    date = args.date or live.now_jst().strftime('%Y%m%d')
    st = load_state(date)
    got = fetcher.fetch('race')
    if got:
        live.ingest_daily_race(con, got[0])
    races = today_races(con, date)
    if races.empty:
        print(f'{date}: 大井の開催なし'); return
    print(f'{date}: 大井 {len(races)}R。特徴量準備中...', flush=True)
    day = live.prepare_day(con, date)
    last_post = post_dt(date, races['post_time'].max())
    last_race_fetch = time.time()
    while True:
        now = live.now_jst()
        try:
            if time.time() - last_race_fetch > 600:  # 10分ごとに出馬表(馬体重・結果)更新
                got = fetcher.fetch('race')
                if got:
                    live.ingest_daily_race(con, got[0]); last_race_fetch = time.time()
            day = cycle(con, fetcher, bundle, st, date, day, now)
        except Exception as exc:  # 取得失敗などは記録して継続（古いデータで判定しないのは check_odds が担保）
            print('ERROR', repr(exc), file=sys.stderr); traceback.print_exc()
        if args.once or now > last_post + timedelta(minutes=50):
            break
        time.sleep(args.tick)
    got = fetcher.fetch('race')
    if got:
        live.ingest_daily_race(con, got[0])
    done = live.settle(con)
    if done:
        notify.send(live.format_results(done, live.performance(con), date))
    print('終了', live.performance(con))


if __name__ == '__main__':
    main()
