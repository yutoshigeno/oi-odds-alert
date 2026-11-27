"""毎日1回(深夜の月次ファイル更新後, 04:30 JST頃)実行: 当月・前月の月次ファイルを取得しDB更新、仮想購入を精算。

公式FAQ A1 に従い、同じ月次ファイルは1日1回まで(fetch_log で管理)。
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keiba import config, ingest, live  # noqa: E402
from keiba.fetch import fetch_monthly  # noqa: E402

now = datetime.now(config.TZ)
prev = (now.replace(day=1) - timedelta(days=1))
con = live.connect()
for ym in sorted({prev.strftime('%Y%m'), now.strftime('%Y%m')}):
    for kind in ('race', 'odds'):
        path = fetch_monthly(kind, ym, force_refresh=True)
        if path:
            print(kind, ym, ingest.ingest_zip(con, path, kind))
done = live.settle(con)
print('settled', len(done), live.performance(con))
