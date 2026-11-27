"""CSV からモデルを学習し、未来の開催日で検証する CLI。"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import DecisionPolicy, backtest, choose_policy, prediction_metrics
from .features import build_features, read_runners
from .model import finished_races, fit_model, save_model, split_by_date


def file_sha256(path: str | Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _final_market(frame: pd.DataFrame) -> pd.DataFrame:
    valid = frame['final_odds'].ge(1).groupby(frame['race_id']).transform('all')
    market = frame.loc[valid].copy()
    inverse = 1 / market['final_odds']
    market['market_probability'] = inverse / inverse.groupby(market['race_id']).transform('sum')
    return market


def _favorite_accuracy(frame: pd.DataFrame) -> dict:
    if 'finish_popularity' not in frame:
        return {'n_races': 0, 'top1_accuracy': None}
    popularity = pd.to_numeric(frame['finish_popularity'], errors='coerce')
    favorites = (frame.loc[popularity.eq(1)].sort_values('horse_no')
                 .drop_duplicates('race_id'))
    return {'n_races': len(favorites), 'top1_accuracy': (
        float(favorites['finish_position'].eq(1).mean()) if len(favorites) else None)}


def _odds_accuracy(frame: pd.DataFrame) -> dict:
    market = _final_market(frame)
    bands = pd.cut(market['final_odds'], bins=[1, 2, 5, 10, 20, 50, np.inf], right=False)
    tied_winner_count = market['finish_position'].eq(1).groupby(market['race_id']).transform('sum')
    market['_win_share'] = market['finish_position'].eq(1).div(tied_winner_count)
    report = {}
    for band, group in market.groupby(bands, observed=True):
        report[str(band)] = {
            'runners': len(group), 'races': group['race_id'].nunique(),
            'predicted_win_rate': float(group['probability'].mean()),
            'observed_win_rate': float(group['_win_share'].mean()),
            'brier_per_runner': float(((group['probability'] - group['_win_share']) ** 2).mean()),
        }
    return report


def _period_summary(frame: pd.DataFrame) -> dict:
    return {'first': str(frame['_race_date'].min()), 'last': str(frame['_race_date'].max()),
            'dates': int(frame['_race_date'].nunique()), 'races': int(frame['race_id'].nunique()),
            'runners': len(frame)}


def _walk_forward(pretest: pd.DataFrame, folds: int) -> list:
    if not folds:
        return []
    days = sorted(pretest['_race_date'].unique())
    edges = np.linspace(max(4, round(len(days) * .6)), len(days), folds + 1, dtype=int)
    results = []
    for left, right in zip(edges, edges[1:]):
        if right <= left:
            continue
        prefix = pretest.loc[pretest['_race_date'] < days[right]] if right < len(days) else pretest
        train_cut = max(1, round(left * .72))
        tune_cut = max(train_cut + 1, round(left * .86))
        tune_cut = min(tune_cut, left - 2)
        train_cut = min(train_cut, tune_cut - 1)
        window = split_by_date(prefix, (days[train_cut], days[tune_cut], days[left - 1], days[left]))
        model, _ = fit_model(window['train'], window['tuning'], window['calibration'])
        prediction = model.predict(window['test'])
        results.append({'period': _period_summary(prediction), 'model': model.name,
                        'accuracy': prediction_metrics(prediction)})
    return results


def _odds_movement(snapshot_report: dict, frame: pd.DataFrame) -> dict:
    bets = snapshot_report['bets']
    if not bets:
        return {'paired': 0}
    picked = pd.DataFrame(bets)
    final = frame[['race_id', 'horse_no', 'final_odds']]
    pairs = picked.merge(final, on=['race_id', 'horse_no']).dropna(subset=['final_odds'])
    if pairs.empty:
        return {'paired': 0}
    change = pairs['final_odds'] / pairs['odds'] - 1
    return {'paired': len(change), 'median_relative_change': float(change.median()),
            'p10_relative_change': float(change.quantile(.1)),
            'p90_relative_change': float(change.quantile(.9)), 'odds_fell_rate': float((change < 0).mean())}


def _live_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if 'live' not in frame:
        return frame.iloc[:0]
    return frame.loc[frame['live'].astype('string').str.lower().isin({'1', 'true'})]


def run_training(runners: Path, out: Path, *, snapshots: Path | None = None,
                 racecards: Path | None = None,
                 walk_forward_folds: int = 0, boundaries: tuple[date, ...] | None = None) -> dict:
    entries = read_runners(runners)
    if not entries['venue'].eq('大井').all():
        raise ValueError('この学習 CLI の対象は大井のみです')
    features = finished_races(build_features(entries))
    periods = split_by_date(features, boundaries)
    model, fitting = fit_model(periods['train'], periods['tuning'], periods['calibration'])
    test = model.predict(periods['test'])
    final_market = _final_market(test)
    pretest = features.loc[features['_race_date'] < test['_race_date'].min()]
    odds = pd.read_csv(snapshots, dtype={'race_id': 'string'}) if snapshots else None
    policy = DecisionPolicy(enabled=False)
    replay_test = test
    replay_races = 0
    if racecards is not None and odds is not None:
        from .replay import prepare_replay

        test_ids = set(test['race_id'])
        policy_ids = set(periods['policy']['race_id'])
        odds = _live_rows(odds)
        cutoff_entries = prepare_replay(
            entries, _live_rows(read_runners(racecards)), race_ids=test_ids | policy_ids, policy=policy,
        )
        cutoff_predictions = model.predict(build_features(cutoff_entries, history=entries))
        replay_races = int(cutoff_predictions['race_id'].nunique())
        policy_training = cutoff_predictions[cutoff_predictions['race_id'].isin(policy_ids)]
        replay_test = cutoff_predictions[cutoff_predictions['race_id'].isin(test_ids)]
        policy = choose_policy(policy_training, odds)
    snapshot_test = backtest(replay_test, odds, policy=policy, mode='snapshots')
    diagnostic = backtest(test, policy=DecisionPolicy(), mode='final_odds')
    interval = snapshot_test['roi_interval'] or {}
    lower = interval.get('lower')
    counts = snapshot_test['metrics']
    validated = bool(replay_races and policy.enabled and counts['n_bets'] - counts['n_refunded'] >= 30
                     and counts['n_unsettled'] == 0 and counts['n_settled_days'] >= 10
                     and lower is not None and lower > 1.)
    disabled_reason = (None if validated else '購入可能時点の実記録または独立した検証での収益性の証拠が不足')
    report = {
        'data_sha256': file_sha256(runners),
        'snapshot_sha256': file_sha256(snapshots) if snapshots is not None else None,
        'racecard_sha256': file_sha256(racecards) if racecards is not None else None,
        'verified_cutoff_replay': {'requested': racecards is not None and odds is not None,
                                   'policy_and_test_races': replay_races,
                                   'test_races': int(test['race_id'].nunique())},
        'input_runners': len(entries), 'input_races': int(entries['race_id'].nunique()),
        'excluded_unsettled_or_small_races': int(entries['race_id'].nunique() - features['race_id'].nunique()),
        'periods': {name: _period_summary(frame) for name, frame in periods.items()},
        'model': fitting,
        'test': {
            'model': prediction_metrics(test),
            'uncalibrated_model': prediction_metrics(model.predict(periods['test'], calibrated=False)),
            'favorite_final_popularity': _favorite_accuracy(test),
            'form_baseline': prediction_metrics(test, probability_col='form_probability'),
            'market_final_odds': prediction_metrics(final_market, probability_col='market_probability'),
            'model_on_market_races': prediction_metrics(final_market),
            'final_market_odds_band_accuracy': _odds_accuracy(test),
        },
        'walk_forward_pretest': _walk_forward(pretest, walk_forward_folds),
        'policy': asdict(policy), 'validated': validated, 'disabled_reason': disabled_reason,
        'snapshots_test': {**snapshot_test, 'odds_movement_on_candidates': _odds_movement(snapshot_test, test)},
        'final_odds_diagnostic_non_executable': diagnostic,
    }
    out.mkdir(parents=True, exist_ok=True)
    save_model(model, out / 'model.joblib')
    deployment_policy = {
        'policy': {**asdict(policy), 'enabled': validated}, 'validated': validated,
        'model_sha256': file_sha256(out / 'model.joblib'), 'mode': 'snapshots',
        'holdout_through': _period_summary(test)['last'], 'disabled_reason': disabled_reason,
    }
    (out / 'policy.json').write_text(json.dumps(deployment_policy, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    test[['race_id', 'start_at', 'venue', 'horse_no', 'probability', 'rank', 'score', 'uncertainty',
          'finish_position']].to_csv(out / 'predictions.csv', index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runners', type=Path)
    parser.add_argument('--snapshots', type=Path, help='発走前に受信したオッズの履歴 CSV')
    parser.add_argument('--racecards', type=Path, help='発走前に受信した出走表の履歴 CSV')
    parser.add_argument('--out', type=Path, default=Path('data/ai-evaluation'))
    parser.add_argument('--walk-forward-folds', type=int, choices=range(0, 6), default=0)
    parser.add_argument('--boundaries', type=date.fromisoformat, nargs=4, metavar='YYYY-MM-DD',
                        help='モデル調整、校正、購入条件調整、最終検証の開始日')
    args = parser.parse_args()
    report = run_training(args.runners, args.out, snapshots=args.snapshots, racecards=args.racecards,
                          walk_forward_folds=args.walk_forward_folds,
                          boundaries=tuple(args.boundaries) if args.boundaries else None)
    result = {key: report[key] for key in ('periods', 'model', 'validated', 'disabled_reason')}
    result['test_model'] = {key: value for key, value in report['test']['model'].items() if key != 'calibration'}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
