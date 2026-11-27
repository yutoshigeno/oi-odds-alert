#!/usr/bin/env bash
# Ubuntu 22.04/24.04 VM 用セットアップ（root で実行）。実行前に内容を確認してください。
set -euo pipefail
apt-get update && apt-get install -y python3-venv git sqlite3
id keiba >/dev/null 2>&1 || useradd -m -d /opt/keiba keiba
cd /opt/keiba
[ -d oi-odds-alert ] || sudo -u keiba git clone https://github.com/yutoshigeno/oi-odds-alert.git
sudo -u keiba python3 -m venv venv
sudo -u keiba venv/bin/pip install -r oi-odds-alert/requirements.txt
# 秘密情報はこのファイルにだけ置く（権限600）。NOTIFY_ENABLED=1 にするまでDiscordへは送信しない。
if [ ! -f keiba.env ]; then
  printf 'TZ=Asia/Tokyo\nNOTIFY_ENABLED=0\nDISCORD_WEBHOOK_URL=\n' > keiba.env
  chown keiba keiba.env; chmod 600 keiba.env
fi
cp oi-odds-alert/deploy/keiba-*.service oi-odds-alert/deploy/keiba-*.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now keiba-daily.timer keiba-runner.timer keiba-retrain.timer
echo "初回は sudo -u keiba を使って bootstrap (scripts/fetch_monthly_bootstrap.py) と run_experiment を実行してください"
