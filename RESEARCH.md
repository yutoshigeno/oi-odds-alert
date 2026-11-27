# 大井単勝モデルの調査記録

調査日 2026年11月28日（日本時間）

## データの入手範囲と利用条件

| 公式データ | 期間と更新 | 開発での用途 |
| --- | --- | --- |
| 月次レース情報 ZIP | 1998年1月以降。午前2時頃に更新。古いレースは欠損の可能性あり | 出馬表、レース一覧、払戻から過去成績と単勝の精算情報を構築 |
| 月次オッズ ZIP | 2026年3月以降。競走成績確定後のオッズ。月内10日単位で分割 | 確定オッズを使う市場比較と参考バックテスト |
| 当日レース・オッズ ZIP | 約2分ごとに更新。オッズには中間情報を含む | 出走状態を追跡し、将来の発走前検証用に時点付きで蓄積 |

NARの説明書は公式ダウンロード機能からのプログラム取得を認めている。取得頻度の上限は当日ファイルが2分に1回、月次ファイルが1日に1回。サイト内の他の画面やURLからプログラムで情報を収集することは控えるよう案内されている。各ファイルの取得時刻とハッシュを記録し、同じファイルの再取得を避ける。 [NAR データダウンロード機能説明書](https://www.keiba.go.jp/pdf/manual/data_pdf_manual.pdf) · [月別開催日程](https://www.keiba.go.jp/KeibaWeb/MonthlyConveneInfo/MonthlyConveneInfoTop) · [本日のレース情報](https://www.keiba.go.jp/KeibaWeb/TodayRaceInfo/TodayRaceInfoTop)

規約は無許可の転載・複製を禁じ、FAQはレース情報の商用利用と改変しての転載を禁じている。プロジェクトで取得した原本とレース単位のデータは開発環境内で扱う。外部配信を具体化するときは、項目と用途を整理して必要な利用許諾を確認する。 [NAR 利用規約](https://www.keiba.go.jp/terms.html) · [NAR FAQ「レース映像や情報の2次利用」](https://www.keiba.go.jp/qa.html#4)

出馬表には、直近までの通算・コース別・距離別成績や騎手との成績に加え、終了後に確定する着順・タイム・着差・人気も入る。説明書は通算成績などの集計基準を発走前と明記している。天候・馬場・馬体重は運用時点で取得可能と確認するまで、履歴での使用に注意する。調教データ、地方移籍前の全履歴、公式の馬・騎手・調教師IDはこの配布仕様からは取れない。馬の履歴をつなぐ際は、名前と生年月日、必要に応じて血統を照合し、特定できない行を欠損として扱う。払戻の同着は複数行となるため、精算では各的中馬の実払戻額を参照する。 [NAR データダウンロード機能説明書のFAQと項目表](https://www.keiba.go.jp/pdf/manual/data_pdf_manual.pdf) · [NAR FAQ「競走ルール」](https://www.keiba.go.jp/qa.html#5)

約10年分のレース情報は仕様上の対象範囲に入る。まず月別に収録レース数、発走時刻、着順、払戻、馬の識別に使う項目の欠損を調べる。公式月次データから過去10年分の発走前オッズの履歴を得ることはできない。利用条件を満たす既存の取得ログを調査し、当日取得を始めてからは同一レースのスナップショットを発走前まで蓄積する。 [NAR データダウンロード機能説明書](https://www.keiba.go.jp/pdf/manual/data_pdf_manual.pdf)

## 先行研究から採用する検証方法

- **レース単位の確率**。Bolton・Chapmanは競走馬の勝率をレース内の選択肢として扱う多項ロジットを検証した。初期比較では単純な過去成績、ロジスティック回帰、LightGBMを同じレースで評価する。レース内でスコアを正規化し、全馬の1着確率が合計100%になる形で出力する。ランキング学習は平均順位の改善と確率の改善を別々に検証する。 [Bolton・Chapman、Management Science](https://pubsonline.informs.org/doi/10.1287/mnsc.32.8.1040) · [LightGBM LGBMRanker](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)
- **確率校正**。レース内でスコアを温度という1つの係数で割ってから正規化すると、勝率の合計を保ちながら確信度を調整できる。温度は校正期間で決め、最終期間で未校正の結果と比較する。的中率のほか、レース単位のLog LossとBrier Score、予測確率帯ごとの実際の勝率と件数を報告する。 [Guoほか、ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) · [Gneiting・Raftery、JASA](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
- **発走前時点の再現**。SugiuraのJRA研究では、発走前に使える項目を洗い出し、未来の時点を最終検証用に確保した。追加した独自の評価項目群は比較モデルの成績を改善しなかった。大井でも学習・設定調整・校正・最終評価を日付順に分け、特徴量の追加ごとに比較する。対戦相手の強さ、騎手、走破タイムの集計には、そのレース前までに確定したデータを使う。精度差の区間は同じレースを組にして推定し、収支は開催日ごとの相関を考慮する。 [Sugiura、Frontiers in Artificial Intelligence](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1896192/full)
- **オッズ変動**。HanyuほかはJRA単勝市場で、締切直前のオッズ変化が最終オッズだけでは捉えられない実現リターンの差に関係することを示した。大井での効果は実測する。購入候補は記録された発走前のオッズで判定し、精算は実払戻を用いる。最終オッズだけで判定した成績は参考値として表示する。初期の仮想購入判断は発走予定5分前を基準とし、実際の判断時刻とデータの取得時刻を保存する。 [Hanyuほか、行動経済学](https://www.jstage.jst.go.jp/article/jbef/18/Special_issue/18_18.S1.pp.S1-S4/_article/-char/ja/) · [東京大学マーケットデザインセンター](https://www.mdc.e.u-tokyo.ac.jp/news/7619/) · [NAR ネット投票の発売締切](https://www.keiba.go.jp/beginner/step4.html)
- **市場を使う比較モデル**。Benterは馬の成績に基づくモデルと市場確率を対数で組み合わせる方法を示した。オッズを使わないモデルの比較相手として、各馬の `1 / オッズ` をレース内で合計1に正規化した市場確率を用いる。市場情報をモデルに組み込む実験は、時点付きの大井オッズを蓄積してから行う。 [Benter、Efficiency of Racetrack Betting Markets](https://doi.org/10.1142/9789812819192_0019)
- **既存の地方競馬AI**。グラッドキューブのKAIBAは地方競馬の出走馬情報、リアルタイムオッズ、確定後の払戻、予想の根拠をスポーツナビ向けに提供している。通知の設計と特徴量調査の参考になる。公表内容からは大井での独立した検証成績や一般向けAPI利用条件は確認できない。 [グラッドキューブ発表](https://corp.glad-cube.com/news/pressrelease/506/)

## 大井の馬場変更

2023年10月29日の開催からオーストラリア産の砂に替わり、砂厚は8 cmから10 cmになった。2024年12月1日から9 cmになった。走破タイムの補正では距離・内外コース・回り方向・馬場状態に加えて砂の変更日を考慮し、変更の前後で精度を比較する。タイム基準の計算に将来の開催結果を含めない。 [TCK 2023年の入れ替え](https://www.tokyocitykeiba.com/news/61420/) · [TCK 2024年の砂厚変更](https://www.tokyocitykeiba.com/news/65689/)

## クラウド運用候補

| 構成 | 適した処理 | 確認する点 |
| --- | --- | --- |
| GitHub Actions | テスト、定期アーカイブ、再学習 | スケジュールは最短5分。混雑時の遅延や実行取りこぼしが仕様にある |
| Cloud Scheduler、Cloud Run、永続ストレージ | 既存Pythonモデルによる当日予想と精算。有力な本番候補 | 課金アカウントと利用量管理が必要。コールドスタート、時刻精度、データ保存費用を試験する |
| Cloudflare Workers Cron、D1 | 軽量な起動処理の試作 | FreeのCron実行はCPU 10 ms。大きなZIP処理や学習は制約に収まるか実測が必要。D1は日次上限を超えるとクエリが止まる |

時刻が重要な取得は、承認後に Cloud Scheduler から認証付きの Cloud Run を起動する構成を優先して試験する。日次の発走予定を参照し、必要な時間帯にだけ取得する。実行間隔はNARの上限に合わせ、再試行や複数ワーカーでも同じ取得枠を重複実行しない。予定時刻、実行開始、ファイル生成・受信、判断時刻、見送り理由を記録し、オッズが古い、欠けている、または締切に間に合わない時は候補を出さない。仮想購入の記録と結果処理には永続ストレージを使い、同じイベントの再処理を安全にする。 [GitHub Actions の schedule](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) · [Cloud Scheduler 配信の仕様](https://docs.cloud.google.com/scheduler/docs/overview) · [Cloud Run のスケジュール実行](https://docs.cloud.google.com/run/docs/triggering/using-scheduler) · [Cloudflare Workers の制限](https://developers.cloudflare.com/workers/platform/limits/) · [Cloudflare D1 の制限](https://developers.cloudflare.com/d1/platform/limits/)

Cloud Schedulerは課金アカウントごとに月3ジョブが無料枠に含まれる。Cloud Runにも無料枠があるが、ストレージやネットワークなどは使用条件ごとに確認する。承認前の動作確認はローカルで実施できる。スケジュール時刻と取得結果を入力した再生試験で、遅延、欠測、連続呼び出し、発走時刻変更、配信先の通信失敗を確認する。 [Cloud Scheduler 料金](https://cloud.google.com/scheduler/pricing) · [Cloud Run 料金](https://cloud.google.com/run/pricing) · [Google Cloud Free Tier](https://docs.cloud.google.com/free/docs/free-cloud-features) · [Cloudflare Cron のローカル試験](https://developers.cloudflare.com/workers/configuration/cron-triggers/)
