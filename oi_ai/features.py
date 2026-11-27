"""レース当日より前に確定した履歴から、オッズ非依存の特徴量を作る。"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import date
from itertools import groupby
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd

JST = 'Asia/Tokyo'
CORE_FIELDS = ('race_id', 'start_at', 'venue', 'horse_id', 'horse_no')
FORM_FIELDS = ('career_form', 'venue_form', 'distance_form', 'jockey_form')
TEXT_FIELDS = (*FORM_FIELDS, 'race_id', 'venue', 'horse_id', 'horse_name', 'jockey_id', 'trainer_id',
               'class_name', 'surface', 'going', 'sex', 'status', 'course_direction', 'weather')
INPUT_NUMERIC = ('distance_m', 'gate', 'age', 'weight_kg', 'body_weight_kg',
                 'body_weight_change_kg', 'finish_position', 'finish_time_seconds',
                 'payout_yen', 'final_odds', 'margin_seconds', 'last_3f_seconds')
CATEGORICAL_FEATURES = ('venue', 'class_name', 'surface', 'going', 'sex', 'course_direction',
                        'weather', 'sand_regime')
NUMERIC_FEATURES = (
    'horse_no', 'distance_m', 'gate', 'age', 'weight_kg', 'body_weight_kg',
    'body_weight_change_kg', 'field_size', 'history_count', 'seasoned_win_rate',
    'recent_finish_fraction', 'last_finish_fraction', 'recent_relative_time',
    'comparable_relative_time', 'recent_margin_seconds', 'recent_last_section_seconds',
    'previous_opponents_rating', 'horse_rating', 'field_rating', 'days_since_run',
    'distance_change', 'venue_changed', 'jockey_changed', 'jockey_win_rate',
    'trainer_win_rate', 'horse_jockey_win_rate', 'venue_win_rate',
    'distance_win_rate', 'going_win_rate', 'gate_course_win_rate',
    'career_form_win_rate', 'venue_form_win_rate', 'distance_form_win_rate', 'jockey_form_win_rate',
    'career_form_starts',
)


def read_runners(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=dict.fromkeys(TEXT_FIELDS, 'string'))


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(CORE_FIELDS) - set(frame.columns)
    if missing:
        raise ValueError(f'出走表に必須列がありません: {sorted(missing)}')
    data = frame.copy()
    for key in TEXT_FIELDS:
        default = 'active' if key == 'status' else ''
        if key not in data:
            data[key] = default
        data[key] = data[key].astype('string').fillna(default).str.strip()
    if any(data[key].eq('').any() for key in ('race_id', 'venue', 'horse_id')):
        raise ValueError('race_id、venue、horse_id は必須です')
    if not data['status'].isin(['active', 'scratched']).all():
        raise ValueError('status は active または scratched です')
    for key in (*INPUT_NUMERIC, 'horse_no'):
        data[key] = pd.to_numeric(data.get(key, np.nan), errors='coerce')
        data[key] = data[key].astype(float).replace([np.inf, -np.inf], np.nan)
    horse_numbers = data['horse_no']
    if (horse_numbers.isna() | (horse_numbers < 1) | (horse_numbers % 1 != 0)).any():
        raise ValueError('horse_no は正の整数です')
    data['horse_no'] = horse_numbers.astype(int)
    starts = [pd.Timestamp(value) for value in data['start_at']]
    if any(pd.isna(stamp) or stamp.tzinfo is None for stamp in starts):
        raise ValueError('start_at はタイムゾーン付き日時が必須です')
    data['start_at'] = pd.to_datetime(starts, utc=True).tz_convert(JST)
    data['_race_date'] = data['start_at'].dt.date
    data['sand_regime'] = np.select(
        [(data['venue'] == '大井') & (data['_race_date'] >= date(2024, 12, 1)),
         (data['venue'] == '大井') & (data['_race_date'] >= date(2023, 10, 29))],
        ['oi_white_9cm', 'oi_white_10cm'], default='earlier_or_other',
    )
    if data.duplicated(['race_id', 'horse_no']).any() or data.duplicated(['race_id', 'horse_id']).any():
        raise ValueError('同一レースに馬番または馬 ID の重複があります')
    if data.groupby('race_id')[['start_at', 'venue']].nunique().gt(1).any().any():
        raise ValueError('同一レースの発走時刻または競馬場が一致しません')
    return data.sort_values(['start_at', 'race_id', 'horse_no']).reset_index(drop=True)


def _summarize(values) -> float:
    valid = [value for value in values if isfinite(value)]
    return mean(valid) if valid else np.nan


class _History:
    def __init__(self):
        self.starts = defaultdict(int)
        self.wins = defaultdict(float)
        self.ratings = defaultdict(lambda: 1500.0)
        self.recent = defaultdict(lambda: deque(maxlen=12))

    def _win_rate(self, key) -> float:
        return (self.wins[key] + 1) / (self.starts[key] + 10)

    @staticmethod
    def _context(runner):
        distance = int(runner['distance_m']) if isfinite(runner['distance_m']) else None
        gate = int(runner['gate']) if isfinite(runner['gate']) else None
        return (runner['venue'], runner['surface'], runner['course_direction'], distance, gate)

    def _keys(self, runner):
        venue, surface, direction, distance, gate = self._context(runner)
        horse = runner['horse_id']
        jockey, trainer, going = (runner[key] for key in ('jockey_id', 'trainer_id', 'going'))
        return {
            'seasoned_win_rate': ('horse', horse),
            'jockey_win_rate': ('jockey', jockey) if jockey else None,
            'trainer_win_rate': ('trainer', trainer) if trainer else None,
            'horse_jockey_win_rate': ('pair', horse, jockey) if jockey else None,
            'venue_win_rate': ('venue', horse, venue),
            'distance_win_rate': ('distance', horse, distance) if distance else None,
            'going_win_rate': ('going', horse, going) if going else None,
            'gate_course_win_rate': ('gate', venue, surface, direction, distance, gate) if distance and gate else None,
        }

    def frame_features(self, race: list[dict]) -> list[dict]:
        field_size = len(race)
        field_rating = mean(self.ratings[runner['horse_id']] for runner in race)
        features = []
        for runner in race:
            horse = runner['horse_id']
            recent = self.recent[horse]
            last = recent[0] if recent else None
            fields = {name: self._win_rate(key) if key else np.nan
                      for name, key in self._keys(runner).items()}
            comparable = [run for run in recent
                          if run['venue'] == runner['venue'] and run['surface'] == runner['surface']
                          and run['going'] == runner['going']
                          and run['course_direction'] == runner['course_direction']
                          and run['sand_regime'] == runner['sand_regime']
                          and abs(run['distance_m'] - runner['distance_m']) <= 200]
            fields.update({
                'field_size': field_size,
                'history_count': self.starts[('horse', horse)],
                'horse_rating': self.ratings[horse],
                'field_rating': field_rating,
                'recent_finish_fraction': _summarize(run['finish_fraction'] for run in list(recent)[:5]),
                'last_finish_fraction': last['finish_fraction'] if last else np.nan,
                'recent_relative_time': _summarize(run['relative_time'] for run in list(recent)[:5]),
                'comparable_relative_time': _summarize(run['relative_time'] for run in comparable),
                'recent_margin_seconds': _summarize(run['margin_seconds'] for run in list(recent)[:5]),
                'recent_last_section_seconds': _summarize(run['last_3f_seconds'] for run in list(recent)[:5]),
                'previous_opponents_rating': _summarize(run['opponents_rating'] for run in list(recent)[:5]),
                'days_since_run': float((runner['_race_date'] - last['_race_date']).days) if last else np.nan,
                'distance_change': runner['distance_m'] - last['distance_m'] if last else np.nan,
                'venue_changed': float(runner['venue'] != last['venue']) if last else np.nan,
                'jockey_changed': (float(runner['jockey_id'] != last['jockey_id'])
                                   if last and runner['jockey_id'] and last['jockey_id'] else np.nan),
            })
            for name in FORM_FIELDS:
                form = runner[name].split('-')
                if len(form) == 4 and all(part.isdecimal() for part in form):
                    counts = [int(part) for part in form]
                    fields[f'{name}_win_rate'] = (counts[0] + 1) / (sum(counts) + 10)
                    if name == 'career_form':
                        fields['career_form_starts'] = float(sum(counts))
                else:
                    fields[f'{name}_win_rate'] = np.nan
                    if name == 'career_form':
                        fields['career_form_starts'] = np.nan
            features.append({**runner, **fields})
        return features

    def add_day(self, races: list[list[dict]]) -> None:
        rating_updates = defaultdict(float)
        for race in races:
            finishers = [runner for runner in race if runner['finish_position'] >= 1]
            winner_count = sum(runner['finish_position'] == 1 for runner in finishers)
            if not winner_count:
                continue
            times = [runner['finish_time_seconds'] for runner in finishers
                     if runner['finish_time_seconds'] > 0]
            reference = median(times) if times else np.nan
            winner_times = [runner['finish_time_seconds'] for runner in finishers
                            if runner['finish_position'] == 1 and runner['finish_time_seconds'] > 0]
            winner_time = min(winner_times) if winner_times else np.nan
            for runner in race:
                horse = runner['horse_id']
                rank = runner['finish_position']
                won = 1.0 / winner_count if rank == 1 else 0.0
                for key in self._keys(runner).values():
                    if key is not None:
                        self.starts[key] += 1
                        self.wins[key] += won
                rivals = [other for other in finishers if other['horse_id'] != horse]
                rating = self.ratings[horse]
                rival_ratings = [self.ratings[other['horse_id']] for other in rivals]
                if rank >= 1 and rivals:
                    changes = []
                    for other, opponent_rating in zip(rivals, rival_ratings):
                        outcome = 1.0 if rank < other['finish_position'] else float(rank == other['finish_position']) / 2
                        expectation = 1 / (1 + 10 ** ((opponent_rating - rating) / 400))
                        changes.append(outcome - expectation)
                    rating_updates[horse] += 20 * mean(changes)
                relative_time = np.nan
                if runner['distance_m'] > 0 and runner['finish_time_seconds'] > 0:
                    relative_time = (runner['finish_time_seconds'] - reference) * 1000 / runner['distance_m']
                self.recent[horse].appendleft({
                    **runner, 'relative_time': relative_time,
                    'margin_seconds': runner['margin_seconds'] if isfinite(runner['margin_seconds']) else (
                        max(0., runner['finish_time_seconds'] - winner_time)
                        if runner['finish_time_seconds'] > 0 and isfinite(winner_time) else np.nan),
                    'finish_fraction': (rank - 1) / max(1, len(race) - 1) if rank >= 1 else np.nan,
                    'opponents_rating': _summarize(rival_ratings),
                })
        for horse, delta in rating_updates.items():
            self.ratings[horse] += delta


def _races_by_day(frame: pd.DataFrame):
    for day, records in groupby(frame.to_dict('records'), key=lambda row: row['_race_date']):
        active_by_race = defaultdict(list)
        for runner in records:
            if runner['status'] == 'active':
                active_by_race[runner['race_id']].append(runner)
        yield day, list(active_by_race.values())


def build_features(entries: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """現在の出走馬に特徴量を付与する。同じ開催日の結果は参照しない。"""
    entries = _prepare(entries)
    history_by_day = dict(_races_by_day(_prepare(history))) if history is not None else {}
    entries_by_day = dict(_races_by_day(entries))
    state = _History()
    result = []
    for day in sorted(entries_by_day.keys() | history_by_day.keys()):
        for race in entries_by_day.get(day, []):
            if len(race) >= 2:
                result.extend(state.frame_features(race))
        completed = entries_by_day.get(day, []) if history is None else history_by_day.get(day, [])
        state.add_day(completed)
    if not result:
        return pd.DataFrame(columns=list(dict.fromkeys([*entries.columns, *NUMERIC_FEATURES])))
    return pd.DataFrame(result)
