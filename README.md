# 大井競馬 単勝予想AI（oi-odds-alert）

NAR公式データを用いて大井競馬の各馬の勝率を機械学習で推定し、単勝オッズとの比較で期待値を計算、
条件を満たすレースだけを**仮想購入**として記録・通知するシステムです。実際の馬券購入は行いません。

> **現状（2026-11-28）**: システムは動作しますが、検証では**回収率100%を超える根拠は得られていません**
>（最終テスト期間の回収率72.5%、確定オッズ使用の楽観的条件）。詳細は EXPERIMENTS.md。

## 仕組み（概要）
1. **データ**: 地方競馬情報サイトの公式「データダウンロード機能」（プログラム取得が認められた唯一の経路）から
   2014年以降の全地方競馬のレース・出走・払戻、2026/03以降の確定オッズを取得しSQLiteに保存。
2. **特徴量**: スピード指数（基準タイム・当日馬場差補正）、Eloレーティング（対戦相手の強さ）、近走推移、
   クラス・距離・競馬場の変化、騎手/調教師成績、騎手×馬、展開（先行馬の数）、休養、移籍推定、レース内での相対値など約100項目（実験v1=92, 現行v1定義=95, v2=101）。
   すべて「そのレース日より前の情報」だけで作る（自動テストで確認）。
3. **モデル**: LightGBM・LambdaRank・XGBoost・CatBoostのアンサンブル。レース内で勝率合計が100%になるよう正規化し、温度スケーリングで校正。
4. **出力**: 各馬の1着確率・予測順位・評価指数(0〜100)・不確実性（モデル間のばらつき）。
5. **判定**: 発走2〜7分前に最新オッズ（生成時刻が6分以内・全頭揃っている場合のみ）で 期待払戻倍率=勝率×オッズ を計算し、条件を満たせば仮想購入。
6. **通知**: Discord（既定はドライラン。`NOTIFY_ENABLED=1` かつ Webhook 設定時のみ送信）。レース後に結果と累計回収率。

## 使い方
```bash
pip install -r requirements.txt
python scripts/fetch_monthly_bootstrap.py data/raw/monthly 201401 202611 race,odds   # 初回のみ(約45分, 15秒間隔)
python scripts/run_experiment.py --rebuild-db --rebuild-features --feature-set v2 --tag v2   # 学習・検証
cp data/models/model_v2.pkl data/models/current.pkl
python scripts/replay_day.py 20261029        # 過去日の再生（動作確認）
python -m keiba.runner                       # 開催日の常駐実行
python scripts/daily_update.py               # 毎日: 月次ファイル更新・精算
python scripts/retrain.py --promote          # 再学習・新旧比較（良い時だけ採用）
python scripts/walk_forward.py               # 年別ウォークフォワード検証
python -m unittest discover -s tests         # テスト（リークテスト含む）
```
クラウド運用: `deploy/`（VM + systemd timer）と docs/cloud_options.md を参照。

## 重要な注意
- 取得データは規約上**無断転載禁止**のため `data/` はGitに含めません（このリポジトリはPublic）。
- 公式FAQに従い、当日ファイルは125秒以上、月次ファイルは1ファイル1日1回までの間隔で取得します。
- 確定オッズでのバックテストは実際より有利です。購入可能時点のオッズでの成績は運用開始後に蓄積します。

## ドキュメント
CLAUDE.md（開発ルール） / ROADMAP.md / PROGRESS.md / EXPERIMENTS.md / TODO.md /
docs/data_sources.md（取得可否） / docs/cloud_options.md / docs/research_survey.md（先行研究）

## 旧試作（monitor.py）
`monitor.py` と `.github/workflows/monitor.yml` は以前の試作（未学習の指数, GitHub Actions 5分間隔）です。
main ブランチで稼働中のため残していますが、新システムへ移行後に停止を推奨します。
