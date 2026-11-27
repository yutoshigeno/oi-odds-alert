"""時系列のモデル比較と、レース単位の勝率校正。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
SPLITS = ('train', 'tuning', 'calibration', 'policy', 'test')
ARTIFACT_VERSION = 1


def individual_races(features: pd.DataFrame):
    return features.groupby('race_id', sort=False).indices.values()


def finished_races(features: pd.DataFrame) -> pd.DataFrame:
    """少なくとも公式の1着があり、2頭以上のレースを評価対象にする。"""
    win = features['finish_position'].eq(1)
    has_winner = win.groupby(features['race_id']).transform('any')
    return features.loc[has_winner].reset_index(drop=True)


def split_by_date(features: pd.DataFrame, boundaries: tuple[date, ...] | None = None) -> dict:
    days = sorted(features['_race_date'].unique())
    if len(days) < 5:
        raise ValueError('学習、モデル調整、確率校正、購入条件調整、最終検証には5開催日以上が必要です')
    if boundaries is None:
        cuts = []
        for index, fraction in enumerate((.55, .70, .82, .91)):
            lower = cuts[-1] + 1 if cuts else 1
            cuts.append(min(max(lower, round(len(days) * fraction)), len(days) - 4 + index))
        boundaries = tuple(days[index] for index in cuts)
    if len(boundaries) != 4 or tuple(sorted(set(boundaries))) != boundaries:
        raise ValueError('4つの期間開始日を昇順で指定してください')
    periods = {}
    edges = (date.min, *boundaries, date.max)
    for name, start, stop in zip(SPLITS, edges, edges[1:]):
        mask = (features['_race_date'] >= start) & (features['_race_date'] < stop)
        periods[name] = features.loc[mask].reset_index(drop=True)
        if periods[name].empty:
            raise ValueError(f'{name} 期間に確定レースがありません')
    return periods


def _estimator(name: str) -> Pipeline:
    numeric = SimpleImputer(strategy='median', keep_empty_features=True, add_indicator=True)
    if name == 'logistic':
        numeric = Pipeline([('impute', numeric), ('scale', StandardScaler())])
        classifier = LogisticRegression(C=.3, max_iter=1200, random_state=42)
    else:
        leaves, min_child = (15, 25) if name == 'lightgbm_15' else (31, 50)
        classifier = LGBMClassifier(
            n_estimators=160, learning_rate=.04, num_leaves=leaves, min_child_samples=min_child,
            reg_lambda=2, verbosity=-1, n_jobs=1, random_state=42,
        )
    preprocessor = ColumnTransformer([
        ('numbers', numeric, list(NUMERIC_FEATURES)),
        ('categories', OneHotEncoder(handle_unknown='ignore', min_frequency=5), list(CATEGORICAL_FEATURES)),
    ]).set_output(transform='default')
    return Pipeline([('features', preprocessor), ('classifier', classifier)])


def _raw_scores(estimator: Pipeline, features: pd.DataFrame) -> np.ndarray:
    matrix = estimator.named_steps['features'].transform(features.loc[:, FEATURES])
    classifier = estimator.named_steps['classifier']
    if isinstance(classifier, LGBMClassifier):
        return classifier.booster_.predict(matrix, raw_score=True, num_threads=1)
    return classifier.decision_function(matrix)


def _normalize(scores: np.ndarray, race_groups: list, temperature: float = 1.) -> np.ndarray:
    probabilities = np.empty(len(scores))
    for indices in race_groups:
        probabilities[indices] = softmax(scores[indices] / temperature)
    return probabilities


def _targets(features: pd.DataFrame, groups: list) -> list:
    winner = features['finish_position'].eq(1).to_numpy()
    targets = [indices[winner[indices]] for indices in groups]
    if not targets or any(len(winners) == 0 for winners in targets):
        raise ValueError('学習・校正用の全レースに確定1着が必要です')
    return targets


def _log_loss(probabilities: np.ndarray, winners: list) -> float:
    return float(np.mean([-np.log(np.clip(probabilities[indices], 1e-15, 1)).mean() for indices in winners]))


@dataclass
class RaceModel:
    name: str
    estimators: dict[str, Pipeline]
    temperature: float
    trained_through: str
    artifact_version: int = ARTIFACT_VERSION

    def _scores(self, frame: pd.DataFrame) -> dict:
        return {name: _raw_scores(estimator, frame) for name, estimator in self.estimators.items()}

    def predict(self, features: pd.DataFrame, *, calibrated: bool = True) -> pd.DataFrame:
        frame = features.reset_index(drop=True).copy()
        if frame.empty:
            return frame.assign(probability=pd.Series(dtype=float), rank=pd.Series(dtype=int),
                                score=pd.Series(dtype=float), uncertainty=pd.Series(dtype=float),
                                form_probability=pd.Series(dtype=float))
        groups = list(individual_races(frame))
        scores = self._scores(frame)
        probability = _normalize(scores[self.name], groups, self.temperature if calibrated else 1.)
        field_size = frame['field_size'].to_numpy(dtype=float)
        other = np.stack([_normalize(value, groups) for value in scores.values()])
        disagreement = np.clip(np.ptp(other, axis=0) * field_size, 0, 1)
        sparse_history = 3 / (3 + frame['history_count'].to_numpy(dtype=float))
        frame['probability'] = probability
        frame['score'] = 100 * probability / (probability + 1 / field_size)
        frame['uncertainty'] = .65 * sparse_history + .35 * disagreement
        frame['rank'] = (frame.sort_values(['probability', 'horse_no'], ascending=[False, True])
                         .groupby('race_id').cumcount().add(1).reindex(frame.index))
        form = frame['seasoned_win_rate'].to_numpy(dtype=float, copy=True)
        for indices in groups:
            form[indices] = form[indices] / form[indices].sum()
        frame['form_probability'] = form
        return frame


def fit_model(train: pd.DataFrame, tuning: pd.DataFrame, calibration: pd.DataFrame) -> tuple[RaceModel, dict]:
    if not train['_race_date'].max() < tuning['_race_date'].min() <= tuning['_race_date'].max() < calibration['_race_date'].min():
        raise ValueError('学習、調整、校正期間が時系列順に分離されていません')
    tune_groups = list(individual_races(tuning))
    tune_winners = _targets(tuning, tune_groups)
    _targets(train, list(individual_races(train)))
    models = {}
    losses = {}
    label = train['finish_position'].eq(1)
    if label.nunique() < 2:
        raise ValueError('学習期間に1着とそれ以外の両方が必要です')
    sample_weight = 1 / train['field_size']
    sample_weight = sample_weight / sample_weight.mean()
    with threadpool_limits(limits=1):
        for name in ('logistic', 'lightgbm_15', 'lightgbm_31'):
            estimator = _estimator(name)
            estimator.fit(train.loc[:, FEATURES], label, classifier__sample_weight=sample_weight)
            scores = _raw_scores(estimator, tuning)
            losses[name] = _log_loss(_normalize(scores, tune_groups), tune_winners)
            models[name] = estimator
    selected = min(losses, key=losses.get)
    cal_scores = _raw_scores(models[selected], calibration)
    cal_groups = list(individual_races(calibration))
    cal_winners = _targets(calibration, cal_groups)

    def calibration_loss(log_temperature):
        return _log_loss(_normalize(cal_scores, cal_groups, np.exp(log_temperature)), cal_winners)

    fitted = minimize_scalar(calibration_loss, bounds=(-2.3, 2.3), method='bounded')
    log_temperature = fitted.x if fitted.success and fitted.fun < calibration_loss(0.) else 0.
    model = RaceModel(selected, models, float(np.exp(log_temperature)), calibration['_race_date'].max().isoformat())
    return model, {
        'tuning_log_loss': losses,
        'selected': selected,
        'temperature': model.temperature,
        'calibration_log_loss_before': calibration_loss(0.),
        'calibration_log_loss_after': calibration_loss(log_temperature),
    }


def save_model(model: RaceModel, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=f'.{target.name}.', delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        joblib.dump(model, temp_path, compress=3)
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)


def load_model(path: str | Path) -> RaceModel:
    """信頼できるローカル環境で生成されたファイル専用。"""
    model = joblib.load(path)
    if not isinstance(model, RaceModel) or model.artifact_version != ARTIFACT_VERSION:
        raise ValueError('対応していないモデルファイルです')
    return model
