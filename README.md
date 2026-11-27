# 大井競馬 単勝予測・仮想購入検証

公式データから出走馬の1着確率を計算し、発走前オッズで単勝の仮想購入条件を検証するPythonプロジェクトです。予測モデルの入力はレース条件と競走履歴です。出走馬の勝率の合計はレースごとに100%になります。予測順位、評価指数、不確実性も出力します。

- 実測結果は [実験記録](EXPERIMENTS.md)、運用状況は [進捗記録](PROGRESS.md) にあります。
- 既存の試作環境の調査は [GitHub調査](REPOSITORY_AUDIT.md)、データの出典や論文は [調査資料](RESEARCH.md) に記録しています。
- 公式ZIP、データ明細、モデルファイル、SQLiteは利用者の管理する保存先に置きます。

## 準備と検証

Python 3.12を使います。コマンドはmacOS・Linux用です。LinuxでLightGBMの読み込みに失敗し、`libgomp.so.1` が不足している場合は `libgomp1` を導入するか、同梱のDocker環境を使います。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-ai.txt
python -m unittest discover -s tests -v
```

一月分の取得とCSV変換を試す例です。`--cache` には他の取得ジョブと共有する保存先を指定します。学習には確定レースが5開催日以上必要で、安定した評価には複数年のデータが望まれます。

```bash
python -m oi_ai.ingest download 2026-10 --cache data/raw
python -m oi_ai.ingest download 2026-10 --kind odds --cache data/raw
python -m oi_ai.ingest import --race data/raw/*-race.zip --odds data/raw/*-odds.zip --output data/oi.csv
```

オッズZIPが手元にない場合は `--odds` とその引数を省きます。過去のレース情報と直前オッズのファイル形式は [調査資料](RESEARCH.md) を参照してください。CSVの主要列は `race_id`、`start_at`（タイムゾーン付き発走時刻）、`venue`、`horse_id`、`horse_no` です。結果の評価には `finish_position`、`payout_yen`（100円当たりの公式払戻額）を使用します。出走取消を `status=scratched` で表します。

```bash
python -m oi_ai.train data/oi.csv --out data/evaluation --walk-forward-folds 3
```

`data/evaluation/report.json` に指標と仮想購入の成績、`predictions.csv` に馬ごとの予測、`model.joblib` に学習済みモデル、`policy.json` にモデルと紐づく購入条件を保存します。`joblib` は自分の環境で生成した信頼できるファイルを使います。

学習、モデル調整、勝率校正、購入条件調整、最終検証は開催日単位の5期間です。`--boundaries` に4つの開始日を順に指定できます。各馬の履歴は開催日前の結果で更新します。同日の結果は翌日以降の特徴量に入ります。確率校正はレース内の合計を保ちます。評価指数は出走頭数が違うレースでも、均等な勝率を50点とする尺度です。不確実性は履歴の少なさとモデル間の予測の差から計算した指標です。

## 当日取得と仮想購入

公式の当日ZIPを取得して、配信時刻と受信時刻をSQLiteに蓄積します。取得に失敗した場合、オッズが古い場合、出走表とオッズの頭数や馬番が合わない場合は仮想購入候補を見送ります。複数の実行が同じSQLiteを使うと、同じ配信元への2分未満の再取得を防げます。

```bash
python -m oi_ai.runtime --db data/paper.sqlite capture --live
python -m oi_ai.runtime --db data/paper.sqlite predict --model data/evaluation/model.joblib --history data/oi.csv
python -m oi_ai.runtime --db data/paper.sqlite settle
python -m oi_ai.runtime --db data/paper.sqlite export data/snapshots.csv
python -m oi_ai.runtime --db data/paper.sqlite export-cards data/racecards.csv
```

`settle PATH` では公式結果ZIPまたは変換済みCSVも使えます。精算結果として的中・返還、払戻・購入額、累計回収率を集計します。次回の学習では `--snapshots data/snapshots.csv --racecards data/racecards.csv` を渡し、発走5分前のオッズと出走状態を復元します。ローカルZIPを使った再生は動作確認用です。購入条件の検証には当日取得の記録を使います。

`predict` は条件ファイルの指定なしで勝率を表示します。運用前の仮想購入をローカルで試すときは `--research-policy` に暫定条件のJSONを指定します。`{}` を指定したファイルは実装の初期値で、発走5分前の価格を基準に最大1点、単勝100円を記録します。暫定条件による記録はDiscord送信の対象外です。

`--policy` には発走前オッズで独立検証を通過した条件ファイルを指定します。精算済みの返還を除く30点以上、精算がある10開催日以上、未精算0点、開催日単位の回収率95%区間の下限が100%超という初期基準を使っています。購入条件は最終検証より前の期間だけで選びます。検証の初期基準や収集期間は [実験記録](EXPERIMENTS.md) に残します。

`predict` に含まれるDiscordプレビューで内容を確認できます。送信機能を使う前に、配信項目とデータ利用条件、送信先を確認します。承認後、検証済み条件から作られた期限内の候補は `DISCORD_WEBHOOK_URL` を秘密環境変数に設定し、`notify --confirm-discord` で送信できます。タイムアウトなど送達が不明な状態は記録され、重複を避けるため自動再送の対象外です。仮想購入機能には馬券を発注する処理がありません。

## 継続運用

`Dockerfile` と `ops/` に単一Linuxホストで回す構成があります。カレンダーと永続ディスクの設定、開始前に測る項目は [運用手順](ops/README.md) を参照してください。

再学習は新しい公式データと発走前スナップショットを追加して、モデルの出力先を既存モデルと分けて行います。`compare` は両方の最終検証後に開催された同じレースで比較し、採用基準を満たしたかを出力します。

```bash
python -m oi_ai.compare data/oi.csv --current data/models/current \
  --candidate data/models/candidate --since YYYY-MM-DD
```

## 既存のオッズ監視試作

以下は `monitor.py` と既存ワークフロー向けの手順です。

## できること

- NAR公式の当日CSV/ZIP（race, odds）を読み込む
- 大井競馬の当日の開催レースを自動抽出する
- 発走10〜20分前は「事前予想」、1〜10分前は「直前予想」を紙上で再計算する
- オッズに応じて買い目候補を更新し、Discordに最大2点の単勝候補と各100円の**紙上買い目**を通知する
- オッズが古い場合、出走馬データが不足する場合は安全側に停止・見送り
- GitHub Actionsで5分ごとに起動（Macを起動しっぱなしにしなくてOK）

**注意：** 初期予想は未学習の試作指数です。馬の強さの推定精度も回収率も検証していません。オッズ×指数は期待回収率ではありません。勝てる仕組みではなく、自動監視・通知の基盤です。投票機能はありません。GitHub定時実行は遅延・スキップの可能性があり、発走3分前の通知を保証しません。

## データ元（公式）

- [NAR当日のレースデータ](https://www.keiba.go.jp/KeibaWeb/DataDownload/RaceDataDownload?type=daily)
- [NAR当日のオッズデータ](https://www.keiba.go.jp/KeibaWeb/DataDownload/OddsDataDownload?type=daily)
- [公式CSV説明書](https://www.keiba.go.jp/pdf/manual/data_pdf_manual.pdf)

公式は **約2分に1回程度** の当日ZIP取得を推奨。本テンプレートは原則5分間隔。サイト利用規約も確認してください。2つのURLはZIPを返すことを外部確認していますが、実行環境からの取得・ZIP解析のライブ動作は未検証です。

## GitHub Actions セットアップ

1. Discordサーバーの任意のチャンネル → **チャンネルを編集** → **連携サービス（Integrations）** → **ウェブフック** → 新規作成 → URLをコピー。Webhook URLは他人に教えない。
2. GitHubで新規リポジトリ `oi-odds-alert` を作る。**追加料金ゼロを優先するならPublic**（コードと紙上予想履歴は公開されます）。**予想履歴を非公開にしたいならPrivate**（無料枠・請求上限の管理が必要）。ZIPの中身をルートにアップロード（`.github/workflows/monitor.yml` の階層を維持）。
3. GitHubのリポジトリ **Settings → Secrets and variables → Actions → New repository secret** で `DISCORD_WEBHOOK_URL` を作成し、値にコピーしたWebhook URLを保存する。
4. 最初に **Actions → Test Discord notification → Run workflow** でDiscord接続だけを確認する。Discordに「✅ 大井競馬・自動予想通知：Discord接続テスト成功」が届けば成功。
5. 次に **Actions → Oi racing paper-pick monitor → Run workflow** でレース監視を手動実行する。大井開催がない時間帯や対象となる発走前の時間帯でなければ、通知なしは正常。
6. Actionsの定時起動が有効なら、大井開催日を自動で判定する（スケジュールは遅延・スキップの可能性あり）。

**料金注意：** GitHubの標準GitHub-hosted runnerはPublicリポジトリで無料です（公開されるのはコードと紙上予想履歴。Discord WebhookはSecretとして保持）。PrivateではGitHub Freeの月2,000分枠を超える可能性が高く、超過時の請求・停止は請求設定によります。必ずBillingのActions予算を確認してください。定期実行は全日12:00〜21:59 JSTに試行するため大井開催がない日にも実行します。

## デモテスト（通知は送らない）

Python 3.9以上（zoneinfo対応）が必要。付属テストファイルのZIPを読み、動作を確認できます。

```bash
LOCAL_RACE_ZIP=tests/sample_race.zip LOCAL_ODDS_ZIP=tests/sample_odds.zip python monitor.py --demo
python -m unittest discover -s tests -p 'test_monitor.py' -v
python -m unittest discover -s tests -p 'test_retry.py' -v
```

Windows PowerShellでは環境変数設定方法が違います。`--demo` であってもZIPを自動生成しないため、付属ファイルをそのまま使ってください。

## 現状の制約・次の改良

- 使用する過去成績は公式出馬表内の要約のみ。上がり、脚質、展開、当日馬場傾向等を学習していない
- 予想ロジックは**暫定試作**。必ず競走結果で的中率・回収率・改善の有無を検証してから実運用を判断する
- 単勝のみ対応。馬連・ワイド・3連複等は未実装
- 公式のタイムスタンプ付きZIPが得られない場合、本番は通知を停止
- CSV形式の更新、配信停止、GitHub Actionsの遅延で通知不能の場合がある
- `state.json` はGitHubのリポジトリ内で保存。Private推奨
- **勝馬投票券の自動購入はしません**
