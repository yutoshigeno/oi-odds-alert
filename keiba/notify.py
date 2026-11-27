"""Discord通知。既定は送信しない(ドライラン)。

実送信の条件: 環境変数 NOTIFY_ENABLED=1 かつ DISCORD_WEBHOOK_URL が設定されていること。
Webhook URL は秘密情報。コード・Git・ログに書かない。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

from . import config


def enabled() -> bool:
    return os.getenv('NOTIFY_ENABLED') == '1' and os.getenv('DISCORD_WEBHOOK_URL', '').startswith('https://discord.com/api/webhooks/')


def send(text: str, *, log_path=None) -> bool:
    """送信できたら True。ドライランでは標準出力とログにのみ書く。"""
    log_path = log_path or (config.DATA / 'state' / 'notify_log.jsonl')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sent = False
    if enabled():
        for chunk in [text[i:i + 1900] for i in range(0, len(text), 1900)]:
            body = json.dumps({'content': chunk, 'allowed_mentions': {'parse': []}}).encode()
            req = urllib.request.Request(os.environ['DISCORD_WEBHOOK_URL'], data=body, method='POST',
                                         headers={'Content-Type': 'application/json', 'User-Agent': config.USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as res:
                if res.status not in (200, 204):
                    raise RuntimeError(f'Discord HTTP {res.status}')
        sent = True
    else:
        print('[DRY-RUN notify]\n' + text, file=sys.stderr)
    with log_path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'sent': sent, 'text': text}, ensure_ascii=False) + '\n')
    return sent
