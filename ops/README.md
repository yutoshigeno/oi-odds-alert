# 大井仮想購入の運用準備

## ローカル起動

```bash
docker build -t oi-paper:local .
docker run --rm --network none oi-paper:local
```

ビルド環境に信頼済みCAバンドルの提供が必要な場合は `docker build --secret id=pip_ca,src=/etc/ssl/certs/ca-certificates.crt -t oi-paper:local .` を使えます。バンドルはパッケージ取得時だけマウントされます。

`paper-cycle.sh` は開催日を確認し、当日ZIPの保存、公式結果での精算、勝率の計算を一巡します。処理先は `OI_DATA_DIR` で変更できます。通常は `/data` に以下を準備します。

| ファイル | 用途 |
| --- | --- |
| `meetings.txt` | 公式の大井開催日を日本時間の `YYYY-MM-DD` で1行ずつ指定 |
| `oi.csv` | 公式ZIPから作成した過去成績 |
| `model/model.joblib` | 自分で学習したモデル |
| `oi-paper.sqlite` | 当日オッズと仮想購入記録。初回に自動作成 |
| `last-prediction.json` | 最新の勝率と仮想購入プレビュー。成功時に置換 |

`OI_RESEARCH_POLICY` に暫定条件のJSONのパスを設定すると、ローカルに研究用の仮想購入を記録します。`OI_VALIDATED_POLICY` には発走前の検証に合格した条件ファイルを使います。両変数がある場合は `OI_VALIDATED_POLICY` が優先されます。予測明細とSQLiteは外部に公開しない保存先で管理します。

## クラウドへの持ち込み

単一Linuxホストの永続ディスクを使う場合、`ops/oi-paper.service` と `ops/oi-paper.timer` を利用できます。データディレクトリの書き込み権はコンテナのUID/GID `10001:10001` に渡します。タイマーは日本時間10:00〜21:59の各分15秒に起動を試みます。休催日は `meetings.txt` で除外します。公式ZIPの取得間隔はSQLiteが2分以上に保ちます。起動の前後で数秒ずれたときも次の分で再判定できます。ローカル確認と運用の両方を行うときは、当日取得を一つの実行元と共有DBに集約します。開催時間に合わせてタイマーと開催日を見直します。

初回は候補を記録せずに、起動予定時刻、実際の取得間隔、公式ZIPの遅延、レスポンスエラー、発走5分前の有効な価格の割合を計測します。SQLiteのバックアップはオンラインバックアップ機能を利用するか、処理を止めた状態で取得します。

既存のGitHub Actionsの遅延観測を受け、発走前の収集には専用タイマーを使う構成です。Cloud SchedulerとCloud Runを採用する場合は、SQLiteと互換性がある永続ディスク構成または外部DBへの移行を先に確認します。クラウドの費用、環境への反映、Discord送信は承認後に行います。 [Cloud Scheduler](https://cloud.google.com/scheduler/docs/overview) · [Cloud Run](https://cloud.google.com/run/docs/triggering/using-scheduler)

`ops/retrain.sh YYYY-MM` は終了した開催月のZIPを追加し、時刻付きオッズ・出走表を出力して月ごとの候補モデルを保存します。運用中のモデルは、新しい開催期間で `oi_ai.compare` を実行し、採用結果とモデル版を記録してから切り替えます。
