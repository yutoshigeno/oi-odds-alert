"""NAR公式「データダウンロード機能」の月次ファイルを丁寧に一括取得する初期化スクリプト。

規約遵守:
- 公式説明書FAQ A2: データダウンロード機能に限りプログラム取得可。
- FAQ A1: 月次ファイルは1日1回が取得頻度の上限 -> 同一ファイルを同日に再取得しない。
- robots.txt Crawl-delay: 10 -> リクエスト間隔は15秒以上。
"""
import sys, time, json, urllib.request
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Asia/Tokyo')
BASE = 'https://www.keiba.go.jp/KeibaWeb/DataDownload/'
UA = 'OiKeibaResearch/0.1 (personal research; polite monthly fetch)'
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
start, end = sys.argv[2], sys.argv[3]  # YYYYMM
kinds = sys.argv[4].split(',') if len(sys.argv) > 4 else ['race']
log_path = out / 'fetch_log.jsonl'
today = datetime.now(TZ).strftime('%Y%m%d')
fetched_today = set()
if log_path.exists():
    for line in log_path.read_text().splitlines():
        r = json.loads(line)
        if r.get('day') == today:
            fetched_today.add((r['kind'], r['ym']))

def months(a, b):
    y, m = int(a[:4]), int(a[4:])
    while (y, m) <= (int(b[:4]), int(b[4:])):
        yield f'{y:04d}{m:02d}'
        m += 1
        if m == 13: y, m = y + 1, 1

for ym in months(start, end):
    for kind in kinds:
        dest = out / kind / f'{ym}.zip'
        if dest.exists() or (kind, ym) in fetched_today:
            continue
        if kind == 'odds' and ym < '202603':
            continue
        url = f"{BASE}{'Race' if kind=='race' else 'Odds'}DataDownload?type=monthly&k_year={ym[:4]}&k_month={int(ym[4:])}"
        req = urllib.request.Request(url, headers={'User-Agent': UA})
        rec = {'day': today, 'kind': kind, 'ym': ym, 'at': datetime.now(TZ).isoformat()}
        try:
            with urllib.request.urlopen(req, timeout=300) as res:
                data = res.read()
                rec['disposition'] = res.headers.get('Content-Disposition', '')
            if data[:2] != b'PK':
                raise ValueError('not zip')
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(dest)
            rec['bytes'] = len(data); rec['ok'] = True
        except Exception as e:
            rec['ok'] = False; rec['error'] = repr(e)[:200]
        with log_path.open('a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(rec, flush=True)
        time.sleep(15)
