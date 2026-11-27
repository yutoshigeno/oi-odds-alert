"""NAR公式CSV(月次/当日)を正規化してSQLiteに格納する。

テーブル:
  races    : 1行=1レース
  entries  : 1行=1出走馬（成績列は結果確定後のみ値あり）
  payouts  : 単勝払戻（同着は複数行）
  odds_final: 確定単勝オッズ（月次オッズファイル, 2026/03以降）
  odds_snap : 当日ファイルから取得した時刻付き単勝オッズ
"""
from __future__ import annotations

import io
import re
import sqlite3
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

FW = str.maketrans('０１２３４５６７８９ＡＢＣＤ', '0123456789ABCD')


def nfkc(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    return unicodedata.normalize('NFKC', str(s)).strip()


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for enc in ('utf-8-sig', 'cp932'):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('decode failed')
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def read_zip(path_or_bytes) -> dict[str, pd.DataFrame]:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    zf = zipfile.ZipFile(io.BytesIO(data))
    out: dict[str, list[pd.DataFrame]] = {}
    for name in zf.namelist():
        base = name.split('/')[-1].lower()
        for kind in ('racelist', 'horselist', 'payback', 'odds'):
            if base.endswith('.csv') and kind in base:
                out.setdefault(kind, []).append(read_csv_bytes(zf.read(name)))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def race_id(venue, date, rno) -> str:
    return f"{date}_{config.VENUE_CODE.get(venue, 99):02d}_{int(rno):02d}"


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.map(lambda v: nfkc(v).replace(',', '').replace('+', '') if nfkc(v) else None), errors='coerce')


def parse_time(v):
    """'1170'->77.0秒, '2043'->123.0+0.3... 形式は [分][秒2桁][1/10秒]."""
    v = nfkc(v)
    if not v or not v.isdigit() or len(v) < 3:
        return np.nan
    tenth = int(v[-1]); sec = int(v[-3:-1]); minute = int(v[:-3] or 0)
    return minute * 60 + sec + tenth / 10


def parse_best_time(v):
    v = nfkc(v)
    if not v:
        return np.nan
    m = re.search(r'(\d+):(\d+)\.(\d)', v)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 10
    m = re.search(r'(\d+)\.(\d)', v)
    return int(m.group(1)) + int(m.group(2)) / 10 if m else np.nan


MARGIN_WORDS = {'ハナ': 0.1, 'アタマ': 0.2, 'クビ': 0.3, '大差': 12.0, '同着': 0.0, '鼻': 0.1, '頭': 0.2, '首': 0.3}


def parse_margin(v):
    """着差(馬身)を数値化。'1.1/2'=1.5, '3/4'=0.75, '大'=大差."""
    v = nfkc(v)
    if not v:
        return np.nan
    if v in MARGIN_WORDS:
        return MARGIN_WORDS[v]
    v = v.split('+')[0]
    m = re.fullmatch(r'(?:(\d+)\.)?(\d+)/(\d+)', v)
    if m:
        return int(m.group(1) or 0) + int(m.group(2)) / int(m.group(3))
    try:
        return float(v)
    except ValueError:
        return np.nan


def parse_record(v):
    """'1-2-3-10' -> (1,2,3,10)."""
    v = nfkc(v)
    parts = re.findall(r'\d+', v or '')
    if len(parts) < 4:
        return (np.nan,) * 4
    return tuple(int(p) for p in parts[:4])


CLASS_RE = re.compile(r'(A|B|C)([1-4])')


def parse_class(name, race_type):
    """レース名から大井の格付け等を抽出し、数値ランク(大きいほど上位)を返す。"""
    n = nfkc(name) or ''
    t = nfkc(race_type) or ''
    if '新馬' in n:
        return 'NEW', 1.0
    if 'JpnI' in n and 'JpnII' not in n:
        return 'JPN1', 12.0
    if 'JpnII' in n and 'JpnIII' not in n:
        return 'JPN2', 11.0
    if 'JpnIII' in n:
        return 'JPN3', 10.5
    if t == '重賞' or '重賞' in n:
        return 'G', 10.0
    if 'OP' in n or 'オープン' in n:
        return 'OP', 9.0
    m = CLASS_RE.search(n)
    if m:
        letter, num = m.group(1), int(m.group(2))
        base = {'A': 8.0, 'B': 6.0, 'C': 3.0}[letter]
        return f'{letter}{num}', base - (num - 1) * 0.6
    if re.search(r'2歳', n):
        return '2YO', 2.0
    if re.search(r'3歳', n):
        return '3YO', 2.5
    return 'UNK', np.nan


def norm_races(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame()
    d['venue'] = df['競馬場'].map(nfkc)
    d['date'] = df['競走年月日'].map(nfkc)
    d['race_no'] = to_num(df['レース番号']).astype('Int64')
    d = d[d['race_no'].notna()].copy()
    df = df.loc[d.index]
    d['race_id'] = [race_id(v, dt, r) for v, dt, r in zip(d['venue'], d['date'], d['race_no'])]
    d['post_time'] = df['発走時刻'].map(nfkc).str.zfill(4)
    d['race_type'] = df['競走種類名称'].map(nfkc)
    d['race_name'] = df['レース名'].map(nfkc)
    d['surface'] = df['芝ダート区分'].map(nfkc)
    d['direction'] = df['回り'].map(nfkc)
    d['distance'] = to_num(df['距離'])
    d['weather'] = df['天候'].map(nfkc)
    d['going'] = df['馬場'].map(nfkc)
    d['field_size'] = to_num(df['頭数'])
    d['conditions'] = df['条件'].map(nfkc)
    d['prize1'] = to_num(df['1着賞金(円)'])
    d['last4f'] = to_num(df['上がり4F'])
    d['last3f'] = to_num(df['上がり3F'])
    lap_cols = [c for c in df.columns if c.startswith('ハロンタイム')]
    d['laps'] = df[lap_cols].apply(lambda r: ','.join(x for x in r if nfkc(x)), axis=1)
    cn = [c for c in df.columns if c.startswith('コーナー名称')]
    co = [c for c in df.columns if c.startswith('コーナー通過順')]
    d['corners'] = df[cn].apply(lambda r: '|'.join(nfkc(x) or '' for x in r), axis=1)
    d['corner_orders'] = df[co].apply(lambda r: '|'.join(nfkc(x) or '' for x in r), axis=1)
    cls = [parse_class(n, t) for n, t in zip(d['race_name'], d['race_type'])]
    d['class_code'] = [c[0] for c in cls]
    d['class_rank'] = [c[1] for c in cls]
    return d.drop_duplicates('race_id', keep='last')


def norm_entries(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame()
    d['venue'] = df['競馬場'].map(nfkc)
    d['date'] = df['競走年月日'].map(nfkc)
    d['race_no'] = to_num(df['レース番号'])
    d['horse_no'] = to_num(df['馬番'])
    keep = d['race_no'].notna() & d['horse_no'].notna()
    d, df = d[keep].copy(), df[keep]
    d['race_id'] = [race_id(v, dt, r) for v, dt, r in zip(d['venue'], d['date'], d['race_no'])]
    d['frame'] = to_num(df['枠番'])
    d['horse_name'] = df['馬名'].map(nfkc)
    d['sex'] = df['性'].map(nfkc)
    d['age'] = to_num(df['齢'])
    d['birthdate'] = df['生年月日'].map(nfkc)
    d['sire'] = df['父馬名'].map(nfkc)
    d['dam'] = df['母馬名'].map(nfkc)
    d['damsire'] = df['母父馬名'].map(nfkc)
    d['jockey'] = df['騎手名'].map(nfkc)
    d['jockey_aff'] = df['騎手所属'].map(nfkc)
    w = df['負担重量'].map(nfkc).fillna('')
    d['apprentice'] = w.str.extract(r'^([▲△☆★◇])')[0].map({'★': 4, '▲': 3, '△': 2, '☆': 1, '◇': 1}).fillna(0)
    d['weight_carried'] = pd.to_numeric(w.str.extract(r'(\d+(?:\.\d+)?)')[0], errors='coerce')
    d['trainer'] = df['調教師'].map(nfkc)
    d['trainer_aff'] = df['調教師所属'].map(nfkc)
    d['owner'] = df['馬主氏名'].map(nfkc)
    d['breeder'] = df['生産牧場名'].map(nfkc)
    d['body_weight'] = to_num(df['馬体重'])
    d['body_weight_diff'] = to_num(df['馬体重増減'])
    for col, src in (('rec_all', '全成績'), ('rec_venue', '当競馬場成績'), ('rec_venue_dist', 'うち当距離成績'), ('rec_jockey', '騎手成績')):
        rec = df[src].map(parse_record)
        for i, s in enumerate(('w', 's', 't', 'o')):
            d[f'{col}_{s}'] = [r[i] for r in rec]
    d['best_time'] = df['最高タイム'].map(parse_best_time)
    fin = df['着順'].map(nfkc)
    d['finish_raw'] = fin
    d['finish'] = pd.to_numeric(fin, errors='coerce')
    d['time_sec'] = df['タイム'].map(parse_time)
    d['margin'] = df['着差'].map(parse_margin)
    d['last3f'] = to_num(df['上がり3F'])
    d['popularity'] = to_num(df['人気'])
    # 馬キー: 公式IDが無いため 馬名+生年月日 で一意化（同名馬は生年月日で区別）
    d['horse_key'] = d['horse_name'].fillna('') + '|' + d['birthdate'].fillna('')
    d['jockey_key'] = d['jockey'].fillna('') + '|' + d['jockey_aff'].fillna('')
    d['trainer_key'] = d['trainer'].fillna('') + '|' + d['trainer_aff'].fillna('')
    return d.drop_duplicates(['race_id', 'horse_no'], keep='last')


def norm_payouts(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame()
    d['venue'] = df['競馬場'].map(nfkc)
    d['date'] = df['競走年月日'].map(nfkc)
    d['race_no'] = to_num(df['レース番号'])
    d = d[d['race_no'].notna()].copy(); df = df.loc[d.index]
    d['race_id'] = [race_id(v, dt, r) for v, dt, r in zip(d['venue'], d['date'], d['race_no'])]
    d['win_no'] = to_num(df['単勝組番'])
    d['win_pay'] = to_num(df['単勝払戻金（円）'])
    d['win_pop'] = to_num(df['単勝人気'])
    for i in (1, 2, 3):
        d[f'place_no{i}'] = to_num(df[f'複勝組番{i}'])
        d[f'place_pay{i}'] = to_num(df[f'複勝払戻金{i}（円）'])
    return d[d['win_no'].notna()].drop_duplicates(['race_id', 'win_no'])


def norm_win_odds(df: pd.DataFrame) -> pd.DataFrame:
    bt = df['賭式'].map(nfkc)
    df = df[bt.isin(['単勝', '単勝式'])]
    d = pd.DataFrame()
    d['venue'] = df['競馬場'].map(nfkc)
    d['date'] = df['競走年月日'].map(nfkc)
    d['race_no'] = to_num(df['レース番号'])
    d['horse_no'] = to_num(df['番号1'])
    d['odds'] = to_num(df['オッズ'])
    d['odds_pop'] = to_num(df['人気'])
    d = d[d['race_no'].notna() & d['horse_no'].notna()]
    d['race_id'] = [race_id(v, dt, r) for v, dt, r in zip(d['venue'], d['date'], d['race_no'])]
    return d.drop_duplicates(['race_id', 'horse_no'], keep='last')


SCHEMA = """
CREATE TABLE IF NOT EXISTS odds_snap (
  race_id TEXT, horse_no INTEGER, odds REAL, odds_pop REAL,
  published_at TEXT, fetched_at TEXT,
  PRIMARY KEY (race_id, horse_no, published_at));
CREATE TABLE IF NOT EXISTS ingest_log (source TEXT PRIMARY KEY, ingested_at TEXT, rows INTEGER);
"""


def connect(path=None) -> sqlite3.Connection:
    con = sqlite3.connect(path or config.DB_PATH)
    con.executescript(SCHEMA)
    return con


def upsert(con, table: str, df: pd.DataFrame, keys: list[str]):
    if df.empty:
        return
    exists = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if not exists:
        df.head(0).to_sql(table, con, index=False)
        con.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ux_{table} ON {table} ({','.join(keys)})")
    cols = [r[1] for r in con.execute(f'PRAGMA table_info({table})')]
    for c in df.columns:
        if c not in cols:
            con.execute(f'ALTER TABLE {table} ADD COLUMN "{c}"')
    df = df.astype(object).where(df.notna(), None)
    q = f"INSERT OR REPLACE INTO {table} ({','.join(map(repr, df.columns))}) VALUES ({','.join('?'*len(df.columns))})".replace("'", '"')
    con.executemany(q, df.itertuples(index=False, name=None))


def ingest_zip(con, path: Path, kind: str):
    tables = read_zip(path)
    n = 0
    if kind == 'race':
        if 'racelist' in tables:
            r = norm_races(tables['racelist']); upsert(con, 'races', r, ['race_id']); n += len(r)
        if 'horselist' in tables:
            e = norm_entries(tables['horselist']); upsert(con, 'entries', e, ['race_id', 'horse_no']); n += len(e)
        if 'payback' in tables:
            p = norm_payouts(tables['payback']); upsert(con, 'payouts', p, ['race_id', 'win_no']); n += len(p)
    elif kind == 'odds' and 'odds' in tables:
        o = norm_win_odds(tables['odds']); upsert(con, 'odds_final', o, ['race_id', 'horse_no']); n += len(o)
    con.execute('INSERT OR REPLACE INTO ingest_log VALUES (?, datetime("now"), ?)', (str(path), n))
    con.commit()
    return n


def ingest_all_monthly(con=None, force=False):
    """月次ZIPをDBへ。前回取込以降に更新されていないファイルはスキップ。"""
    from datetime import datetime, timezone
    con = con or connect()
    done = dict(con.execute('SELECT source, ingested_at FROM ingest_log').fetchall())
    for kind in ('race', 'odds'):
        for p in sorted((config.RAW_MONTHLY / kind).glob('*.zip')):
            if not force and str(p) in done:
                mt = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                if done[str(p)] >= mt:
                    continue
            n = ingest_zip(con, p, kind)
            print(kind, p.name, n, flush=True)
    for t, cols in (('entries', 'horse_key'), ('entries', 'date'), ('races', 'date')):
        con.execute(f'CREATE INDEX IF NOT EXISTS ix_{t}_{cols} ON {t} ({cols})')
    con.commit()
    return con
