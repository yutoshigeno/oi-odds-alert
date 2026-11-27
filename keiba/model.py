"""勝率モデル: 学習・レース内正規化・温度スケーリング校正・評価。

すべてのモデルは「馬ごとのスコア s」を出し、レース内 softmax(s / T) で勝率にする。
これによりレース内の勝率合計は常に1(100%)になる。T は校正期間で log loss 最小化で決める。
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .features import FEATURES

SPLITS = {
    'train': ('20160101', '20241231'),
    'valid': ('20250101', '20250831'),   # 早期終了・ハイパラ
    'calib': ('20250901', '20260228'),   # 確率校正(温度)
    'tune': ('20260301', '20260630'),    # 購入条件の決定（確定オッズあり）
    'test': ('20260701', '20261231'),    # 最終テスト（条件決定後に1回だけ見る）
}


def split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    a, b = SPLITS[name]
    return df[(df['date'] >= a) & (df['date'] <= b)]


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """学習・評価対象: 結果確定済み・実出走馬・1レース4頭以上・勝ち馬がちょうど1頭以上。"""
    d = df[df['started'] & df['has_result'] & (df['n_start'] >= 4)]
    nw = d.groupby('race_id')['win'].transform('sum')
    return d[nw >= 1].sort_values(['date', 'race_id', 'horse_no'])


# ---------------------------------------------------------------- race softmax utils
def race_softmax(score: np.ndarray, race: np.ndarray, T: float = 1.0) -> np.ndarray:
    s = pd.Series(score / T)
    m = s.groupby(race).transform('max')
    e = np.exp(s - m)
    return (e / e.groupby(race).transform('sum')).to_numpy()


def race_logloss(p: np.ndarray, win: np.ndarray, race: np.ndarray) -> float:
    """レース単位の多クラスlog loss = -mean_race log p(勝ち馬)。同着は平均。"""
    d = pd.DataFrame({'p': p, 'w': win, 'r': race})
    d = d[d['w'] == 1]
    return float(-np.log(np.clip(d.groupby('r')['p'].mean(), 1e-12, 1)).mean())


def fit_temperature(score, win, race) -> float:
    res = minimize_scalar(lambda t: race_logloss(race_softmax(score, race, t), win, race),
                          bounds=(0.05, 20), method='bounded')
    return float(res.x)


# ---------------------------------------------------------------- models
@dataclass
class ScoreModel:
    kind: str
    features: list[str]
    params: dict = field(default_factory=dict)
    model: object = None
    T: float = 1.0
    extra: dict = field(default_factory=dict)

    def fit(self, tr: pd.DataFrame, va: pd.DataFrame):
        X, Xv = tr[self.features], va[self.features]
        if self.kind == 'lgb_bin':
            import lightgbm as lgb
            p = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
                     feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                     verbose=-1, seed=self.params.get('seed', 0), num_threads=4)
            p.update(self.params.get('lgb', {}))
            self.model = lgb.train(p, lgb.Dataset(X, tr['win']), 3000,
                                   valid_sets=[lgb.Dataset(Xv, va['win'])],
                                   callbacks=[lgb.early_stopping(100, verbose=False)])
        elif self.kind == 'lgb_rank':
            import lightgbm as lgb
            rel = lambda d: np.select([d['finish'] == 1, d['finish'] == 2, d['finish'] == 3], [3, 1, 0], 0)
            grp = lambda d: d.groupby('race_id', sort=False).size().to_numpy()
            p = dict(objective='lambdarank', learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
                     feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                     lambdarank_truncation_level=3, eval_at=[1], label_gain=[0, 1, 3, 7],
                     verbose=-1, seed=self.params.get('seed', 0), num_threads=4)
            self.model = lgb.train(p, lgb.Dataset(X, rel(tr), group=grp(tr)), 3000,
                                   valid_sets=[lgb.Dataset(Xv, rel(va), group=grp(va))],
                                   callbacks=[lgb.early_stopping(100, verbose=False)])
        elif self.kind == 'xgb_bin':
            import xgboost as xgb
            self.model = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5,
                                           min_child_weight=20, subsample=0.8, colsample_bytree=0.7,
                                           reg_lambda=5.0, tree_method='hist', n_jobs=4,
                                           early_stopping_rounds=100, eval_metric='logloss')
            self.model.fit(X, tr['win'], eval_set=[(Xv, va['win'])], verbose=False)
        elif self.kind == 'cat_bin':
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
                                            od_type='Iter', od_wait=100, verbose=False, thread_count=4,
                                            random_seed=self.params.get('seed', 0))
            self.model.fit(X, tr['win'], eval_set=(Xv, va['win']))
        elif self.kind == 'clogit':
            self._fit_clogit(tr)
        else:
            raise ValueError(self.kind)
        return self

    # 条件付きロジット（レース内多項ロジット, 線形）
    def _prep_lin(self, d):
        X = d[self.features].astype(float)
        if 'mu' not in self.extra:
            self.extra['mu'] = X.mean().to_dict()
            self.extra['sd'] = (X.std() + 1e-9).to_dict()
        mu, sd = pd.Series(self.extra['mu']), pd.Series(self.extra['sd'])
        Z = ((X - mu) / sd).clip(-5, 5)
        miss = X.isna().astype(float).add_suffix('_na')
        return np.hstack([Z.fillna(0).to_numpy(), miss.to_numpy()])

    def _fit_clogit(self, tr):
        Xa = self._prep_lin(tr)
        codes = pd.factorize(tr['race_id'])[0]
        win = tr['win'].to_numpy().astype(float)
        lam = self.params.get('l2', 1.0)
        nr = codes.max() + 1

        def f(w):
            s = Xa @ w
            m = np.zeros(nr); np.maximum.at(m, codes, s)
            e = np.exp(s - m[codes])
            z = np.zeros(nr); np.add.at(z, codes, e)
            p = e / z[codes]
            nw = np.zeros(nr); np.add.at(nw, codes, win)
            wt = win / np.maximum(nw[codes], 1)
            ll = -(wt * np.log(np.clip(p, 1e-15, 1))).sum() / nr
            hasw = (nw[codes] > 0).astype(float)
            g = Xa.T @ ((p - wt) * hasw) / nr
            return ll + lam * (w @ w) / nr, g + 2 * lam * w / nr

        res = minimize(f, np.zeros(Xa.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 500})
        self.model = res.x

    def score(self, d: pd.DataFrame) -> np.ndarray:
        X = d[self.features]
        if self.kind == 'lgb_bin':
            p = np.clip(self.model.predict(X), 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p))
        if self.kind == 'lgb_rank':
            return self.model.predict(X)
        if self.kind in ('xgb_bin', 'cat_bin'):
            p = np.clip(self.model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p))
        if self.kind == 'clogit':
            return self._prep_lin(d) @ self.model
        raise ValueError(self.kind)

    def calibrate(self, ca: pd.DataFrame):
        self.T = fit_temperature(self.score(ca), ca['win'].to_numpy(), ca['race_id'].to_numpy())
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        return race_softmax(self.score(d), d['race_id'].to_numpy(), self.T)


class Ensemble:
    """校正済み各モデルの log 確率の重み付き平均 → 再度レース内正規化 → 温度再校正。"""

    def __init__(self, members: list[ScoreModel], weights=None):
        self.members = members
        self.weights = weights or [1 / len(members)] * len(members)
        self.T = 1.0
        self.kind = 'ensemble'

    def score(self, d):
        return sum(w * np.log(np.clip(m.predict_proba(d), 1e-12, 1)) for m, w in zip(self.members, self.weights))

    def calibrate(self, ca):
        self.T = fit_temperature(self.score(ca), ca['win'].to_numpy(), ca['race_id'].to_numpy())
        return self

    def predict_proba(self, d):
        return race_softmax(self.score(d), d['race_id'].to_numpy(), self.T)

    def member_spread(self, d) -> np.ndarray:
        """モデル間の勝率のばらつき(対数標準偏差) = 不確実性の指標。"""
        L = np.vstack([np.log(np.clip(m.predict_proba(d), 1e-9, 1)) for m in self.members])
        return L.std(axis=0)


# ---------------------------------------------------------------- metrics
def evaluate(p: np.ndarray, d: pd.DataFrame) -> dict:
    win, race = d['win'].to_numpy(), d['race_id'].to_numpy()
    tmp = pd.DataFrame({'p': p, 'w': win, 'r': race})
    top = tmp.loc[tmp.groupby('r')['p'].idxmax()]
    n_r = tmp['r'].nunique()
    # 一様分布(1/頭数)との比較で疑似R2 (Benter 1994 の指標)
    ll = race_logloss(p, win, race)
    ll0 = race_logloss(1 / tmp.groupby('r')['p'].transform('size').to_numpy(), win, race)
    # 校正: 予測勝率の10分位ごとの実勝率
    tmp['bin'] = pd.qcut(tmp['p'], 10, labels=False, duplicates='drop')
    cal = tmp.groupby('bin').agg(pred=('p', 'mean'), act=('w', 'mean'), n=('w', 'size'))
    ece = float((cal['n'] * (cal['pred'] - cal['act']).abs()).sum() / cal['n'].sum())
    return {
        'races': int(n_r),
        'top1_hit': float(top['w'].mean()),
        'logloss': ll,
        'pseudo_r2': 1 - ll / ll0,
        'brier': float(((tmp['p'] - tmp['w']) ** 2).mean()),
        'ece': ece,
    }


def strength_index(p: np.ndarray, n_start: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """100点満点の評価指数。log(勝率×頭数) (頭数補正した相対強さ) の歴史的分布に対するパーセンタイル。"""
    v = np.log(np.clip(p * n_start, 1e-9, None))
    ref = np.sort(v if ref is None else ref)
    return np.round(100 * np.searchsorted(ref, v, side='right') / len(ref), 1)


def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def load(path: Path):
    with open(path, 'rb') as f:
        return pickle.load(f)
