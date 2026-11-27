"""NAR公式 月次ファイルの丁寧な取得（1ファイル1日1回まで・15秒間隔）。"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime

from . import config

LOG = config.RAW_MONTHLY / 'fetch_log.jsonl'


def _fetched_today(kind, ym, today):
    if not LOG.exists():
        return False
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('day') == today and r.get('kind') == kind and r.get('ym') == ym and r.get('ok'):
            return True
    return False


def fetch_monthly(kind: str, ym: str, force_refresh=False):
    """月次ZIPを取得して保存パスを返す。既に今日取得済みなら既存ファイルを返す。"""
    if kind == 'odds' and ym < '202603':
        return None
    dest = config.RAW_MONTHLY / kind / f'{ym}.zip'
    today = datetime.now(config.TZ).strftime('%Y%m%d')
    if dest.exists() and (not force_refresh or _fetched_today(kind, ym, today)):
        return dest
    url = (f"{config.NAR_BASE}{'Race' if kind == 'race' else 'Odds'}DataDownload"
           f"?type=monthly&k_year={ym[:4]}&k_month={int(ym[4:])}")
    rec = {'day': today, 'kind': kind, 'ym': ym, 'at': datetime.now(config.TZ).isoformat()}
    try:
        req = urllib.request.Request(url, headers={'User-Agent': config.USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as res:
            data = res.read()
            rec['disposition'] = res.headers.get('Content-Disposition', '')
        if data[:2] != b'PK':
            raise ValueError('not zip')
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(dest)
        rec.update(ok=True, bytes=len(data))
    except Exception as exc:  # noqa: BLE001
        rec.update(ok=False, error=repr(exc)[:200])
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    time.sleep(config.MONTHLY_MIN_INTERVAL_SEC)
    return dest if dest.exists() else None
