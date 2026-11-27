"""共通設定。秘密情報は環境変数からのみ読む（コードやGitに書かない）。"""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Asia/Tokyo')
ROOT = Path(os.getenv('KEIBA_ROOT', Path(__file__).resolve().parents[1]))
DATA = Path(os.getenv('KEIBA_DATA', ROOT / 'data'))
RAW_MONTHLY = DATA / 'raw' / 'monthly'
RAW_DAILY = DATA / 'raw' / 'daily'
DB_PATH = Path(os.getenv('KEIBA_DB', DATA / 'keiba.db'))
MODELS = Path(os.getenv('KEIBA_MODELS', DATA / 'models'))
REPORTS = ROOT / 'reports'

TARGET_VENUE = '大井'
SOUTH_KANTO = ('大井', '川崎', '船橋', '浦和')

NAR_BASE = 'https://www.keiba.go.jp/KeibaWeb/DataDownload/'
USER_AGENT = 'OiKeibaResearch/0.2 (personal research; follows official download FAQ)'
# 公式FAQ A1: 当日ファイルは2分に1回が上限。安全側に余裕をとる。
DAILY_MIN_INTERVAL_SEC = 125
MONTHLY_MIN_INTERVAL_SEC = 15

VENUE_CODE = {
    '帯広ば': 3, '門別': 30, '盛岡': 10, '水沢': 11, '浦和': 18, '船橋': 19, '大井': 20,
    '川崎': 21, '金沢': 22, '笠松': 23, '名古屋': 24, '園田': 27, '姫路': 28, '高知': 31,
    '佐賀': 32, '中京': 33,
}
