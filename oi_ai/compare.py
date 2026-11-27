"""同じ未使用期間で稼働候補と新モデルを評価し、採用可否を記録する。"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from .evaluation import prediction_metrics
from .features import build_features, read_runners
from .model import finished_races, load_model
from .train import file_sha256


def _paired_improvement(current, candidate) -> dict | None:
    by_day = []
    for day, before in current.groupby('_race_date'):
        after = candidate[candidate['_race_date'] == day]
        previous = prediction_metrics(before)
        proposed = prediction_metrics(after)
        races = previous['n_races']
        if races:
            by_day.append(((previous['log_loss'] - proposed['log_loss']) * races, races))
    if len(by_day) < 5:
        return None
    totals = np.asarray(by_day)
    rng = np.random.default_rng(20261128)
    bootstrapped = []
    for _ in range(1000):
        difference, races = totals[rng.integers(len(totals), size=len(totals))].sum(axis=0)
        bootstrapped.append(difference / races)
    lower, upper = np.quantile(bootstrapped, [.025, .975])
    return {'lower': float(lower), 'upper': float(upper), 'meeting_days': len(totals)}


def compare_models(runners: Path, current_dir: Path, candidate_dir: Path, since: date) -> dict:
    artifacts = []
    for directory in (current_dir, candidate_dir):
        model_path = directory / 'model.joblib'
        policy = json.loads((directory / 'policy.json').read_text(encoding='utf-8'))
        if policy.get('model_sha256') != file_sha256(model_path):
            raise ValueError(f'{directory}: policy.json とモデルが一致しません')
        model = load_model(model_path)
        end = max(date.fromisoformat(model.trained_through), date.fromisoformat(policy['holdout_through']))
        if since <= end:
            raise ValueError('新旧モデルの最終検証期間より後の開催日を指定してください')
        artifacts.append((model, policy))
    entries = read_runners(runners)
    features = finished_races(build_features(entries))
    evaluation = features[features['_race_date'] >= since]
    if evaluation.empty:
        raise ValueError('指定開始日以降に確定レースがありません')
    (current_model, _), (candidate_model, candidate_policy) = artifacts
    current = current_model.predict(evaluation)
    candidate = candidate_model.predict(evaluation)
    before, after = prediction_metrics(current), prediction_metrics(candidate)
    interval = _paired_improvement(current, candidate)
    eligible = (candidate_policy.get('validated') is True and candidate_policy.get('mode') == 'snapshots'
                and candidate_policy.get('policy', {}).get('enabled') is True
                and interval is not None and interval['lower'] > 0
                and after['n_races'] >= 50 and after['brier_score'] <= before['brier_score'])
    return {'from_date': str(since), 'current': before, 'candidate': after,
            'log_loss_improvement_interval': interval, 'eligible_for_adoption': eligible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runners', type=Path)
    parser.add_argument('--current', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--since', required=True, type=date.fromisoformat)
    args = parser.parse_args()
    print(json.dumps(compare_models(args.runners, args.current, args.candidate, args.since),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
