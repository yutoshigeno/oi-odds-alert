# CLAUDE.md — 開発方針・作業ルール

このリポジトリは「大井競馬 単勝予想AI」の開発用。別セッションでも継続できるよう、作業前に
README.md / PROGRESS.md / TODO.md / EXPERIMENTS.md を読むこと。

## 絶対ルール
1. **データの転載禁止**: NAR公式データ(地方競馬情報サイト)は利用規約で無断転載・複製が禁止。
   このリポジトリは **Public** なので `data/`（生データ・DB・特徴量・モデル・予測）を絶対にコミットしない（.gitignore 済）。
   コミットしてよいのはコード・ドキュメント・集計済み評価指標(reports/*.json)のみ。
2. **取得ルール**（公式「データダウンロード機能説明書」FAQ）:
   - プログラム取得が認められるのは `/KeibaWeb/DataDownload/` の当日・月次ファイルのみ。他ページのスクレイピング禁止。
   - 当日ファイル: 2分に1回まで（本システムは125秒以上の間隔）。月次ファイル: 1ファイル1日1回まで、リクエスト間隔15秒。
3. **未来情報の混入禁止**: 特徴量は対象レース日より前の確定情報＋発走前公表情報のみ。
   変更したら `python -m unittest tests.test_keiba` のリークテストを必ず通す。
4. **最終テスト期間を見て購入条件を調整しない**。条件は `tune` 期間で決め、`test` は確認のみ。
5. **確定オッズでのバックテストと、購入可能時点オッズでの結果を必ず区別して報告**。
6. 実際の馬券購入は自動化しない。Discord送信は `NOTIFY_ENABLED=1` のときのみ（ユーザー確認後に有効化）。
7. APIキー・Webhook URL はコード・Git・ログに書かない（環境変数 / `/opt/keiba/keiba.env`）。
8. 追加料金が発生するクラウド契約・本番反映・外部への実通知は事前にユーザーへ確認。
9. 実行していない検証を「完了」と書かない。結果が悪くても正確に記録する。
10. 報告は日本語。専門用語には簡単な説明を付ける。

## 構成
- `keiba/ingest.py` CSV正規化→SQLite / `keiba/features.py` 特徴量 / `keiba/model.py` モデル・校正・評価
- `keiba/backtest.py` 仮想購入集計 / `keiba/live.py` 当日処理 / `keiba/runner.py` 常駐ランナー / `keiba/notify.py` Discord
- `scripts/` 取得・実験・再学習・再生 / `deploy/` systemd / `reports/` 実験結果(集計のみ)
- 旧試作 `monitor.py` と `.github/workflows/monitor.yml` は main ブランチで稼働中のため削除していない。

## 作業手順の型
1. 変更 → `python -m unittest discover -s tests` → 実験は `scripts/run_experiment.py` → 結果を EXPERIMENTS.md に追記
2. PROGRESS.md / TODO.md を更新してから作業を止める
3. 開発ブランチ `claude/sleepy-bardeen-6nwkhn` にコミット・push（mainへの反映はユーザー確認後）
