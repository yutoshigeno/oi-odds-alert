# 既存 GitHub 環境の調査

調査日 2026年11月28日（日本時間）。`yutoshigeno/oi-odds-alert` の `main`、先頭コミット `4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc` を基準とした。GitHub のブランチ、タグ、リリース、プルリクエスト、Actions の実行履歴・アーティファクト・キャッシュ、デプロイ履歴・環境と、作業用に複製した Git 履歴を読み取りで確認した。 [基準コミット](https://github.com/yutoshigeno/oi-odds-alert/commit/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc)

## リポジトリとデータの所在

| 項目 | 確認できた内容 |
| --- | --- |
| `oi-odds-alert` | 公開リポジトリ。リモートの開発ブランチは調査時点で存在せず、`main` から到達できる履歴は27コミット、延べ11パス。タグ・リリース・プルリクエストはいずれも0件。 [ブランチ](https://github.com/yutoshigeno/oi-odds-alert/branches) [履歴](https://github.com/yutoshigeno/oi-odds-alert/commits/main/) |
| `oi-odds-collector-pilot` | 指定 URL と認証済み GitHub API のブランチ・ワークフロー・アーティファクト・リリース照会が HTTP 404。接続済み GitHub のリポジトリ検索でも該当なし。名称変更、未公開、権限範囲などの事情は確認できていない。 [指定 URL](https://github.com/yutoshigeno/oi-odds-collector-pilot) |
| 実データと学習資産 | `oi-odds-alert` の全追跡履歴には、SQLite、学習用データ一式、モデル、学習コード、学習結果が見当たらなかった。Actions の現存アーティファクト・キャッシュも0件。依頼書にある約2,000レース・約24,000頭分の所在と既存モデルの成績は未確認。 [基準ファイル一覧](https://github.com/yutoshigeno/oi-odds-alert/tree/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc) [Actions](https://github.com/yutoshigeno/oi-odds-alert/actions) |
| 利用できる資産 | 当日 ZIP の解析、発走時刻に応じた監視、取得エラー時の再試行・見送り、Discord メッセージ、テスト用 ZIP 2点、単体テストがある。`state.json` は最新日だけの通知時刻・候補馬番を保持する。 [監視コード](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/monitor.py) [テスト](https://github.com/yutoshigeno/oi-odds-alert/tree/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/tests) [通知状態](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/state.json) |

## 現行ロジックと再現確認

- `python -m unittest discover -s tests -v` を実行し、18件すべて成功した。付属 ZIP の `--demo` も実行し、サンプルレースについて候補2頭がコンソールに出力された。外部通知と状態書き込みを行わない経路で確認した。対象はパーサー、仮の選別処理、取得失敗時の制御であり、実レースでの予測精度・回収率は未検証。 [テスト](https://github.com/yutoshigeno/oi-odds-alert/tree/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/tests) [デモ手順](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/README.md#デモテスト通知は送らない)
- 現行の指数は、逆数オッズから求めた市場の推定勝率を80%、過去成績の要約から求めた手計算の指数を20%で合成している。オッズ2.0〜20.0倍・参考倍率1.08以上の条件と最大2頭の上限は固定値。オッズを使わない独立した勝率推定、確率校正、時系列バックテスト、回収率の検証が必要。 [指数・候補選別](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/monitor.py#L182-L220)
- 付属の4頭立てデータから単勝オッズを1頭分取り除くと、残り3頭だけで確率を正規化し、除いた馬によらず2頭の候補が出た。出走取消を反映した出走馬一覧とオッズを突き合わせ、欠損時は判定を保留できる構成が必要。 [オッズ処理と候補選別](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/monitor.py#L168-L220)
- 発走前のフェーズ判定を取得後にやり直し、ZIP の配信時刻が取れない場合と8分を超えて古い場合は停止する。将来の配信時刻を拒否する判定、スナップショットごとの実取得時刻・出走馬・オッズの履歴は未実装。確定オッズと発走前に取得したオッズを区別するバックテストには、その履歴が必要。 [取得・通知処理](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/monitor.py#L262-L318)

## 通知と運用

- 監視ワークフローは手動で無効化済み。Discord 接続テスト用ワークフローは有効だが手動起動専用。既存履歴では2026年10月27日に接続テストが成功しており、Webhook の現在の疎通は未検証。監視・接続テストの起動、設定変更、外部通知の送信は実施していない。 [監視ワークフロー](https://github.com/yutoshigeno/oi-odds-alert/actions/workflows/monitor.yml) [接続テストの既存履歴](https://github.com/yutoshigeno/oi-odds-alert/actions/runs/40445465993)
- 5分間隔の設定に対し、2026年10月30日（日本時間）の予定実行14件は、実行記録の間隔が最短33分54秒、中央値44分14秒、最長62分07秒だった。現存する全58件の予定実行は57件成功・1件失敗。ワークフローの成功は、発走前の狙った時間に実行されたことや通知が届いたことを示す指標としては使えない。 [定期実行設定](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/.github/workflows/monitor.yml#L1-L10) [最長間隔の前後](https://github.com/yutoshigeno/oi-odds-alert/actions/runs/41013407886) [次の実行](https://github.com/yutoshigeno/oi-odds-alert/actions/runs/41019600041) [失敗した実行](https://github.com/yutoshigeno/oi-odds-alert/actions/runs/40846789068)
- 通知状態はワークフロー成功時に公開ブランチへコミットされる。送信後にジョブや Git の保存処理が失敗すると、再実行時の重複送信が起き得る。継続運用には、実取得時刻の保存、結果・払戻の取り込み、仮想購入の確定・集計、通知の送信状態の記録、再学習時のモデル比較が必要。 [状態の保存](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/.github/workflows/monitor.yml#L27-L37) [通知の記録順序](https://github.com/yutoshigeno/oi-odds-alert/blob/4616f1942b3b3ceab2ead680d9c8f1d4a0f7cadc/monitor.py#L304-L318)
