#!/bin/sh
set -eu

DATA_DIR=${OI_DATA_DIR:-/data}
MODEL_DIR=${OI_MODEL_DIR:-$DATA_DIR/model}
DB_PATH=$DATA_DIR/oi-paper.sqlite
MEETINGS_FILE=$DATA_DIR/meetings.txt
TODAY=$(TZ=Asia/Tokyo date +%F)

# The allowlist contains only publicly announced Oi meeting dates, one YYYY-MM-DD per line.
if [ ! -r "$MEETINGS_FILE" ]; then
    printf '%s\n' 'meetings.txt が見つかりません' >&2
    exit 1
fi
if ! grep -Fqx "$TODAY" "$MEETINGS_FILE"; then
    printf '%s\n' "大井の指定開催日外: $TODAY"
    exit 0
fi

CAPTURE_STATUS=0
python -m oi_ai.runtime --db "$DB_PATH" capture --live || CAPTURE_STATUS=$?
python -m oi_ai.runtime --db "$DB_PATH" settle
if [ "$CAPTURE_STATUS" -ne 0 ]; then
    exit "$CAPTURE_STATUS"
fi

if [ -r "$MODEL_DIR/model.joblib" ] && [ -r "$DATA_DIR/oi.csv" ]; then
    set -- --model "$MODEL_DIR/model.joblib" --history "$DATA_DIR/oi.csv"
    if [ -n "${OI_VALIDATED_POLICY:-}" ]; then
        set -- "$@" --policy "$OI_VALIDATED_POLICY"
    elif [ -n "${OI_RESEARCH_POLICY:-}" ]; then
        set -- "$@" --research-policy "$OI_RESEARCH_POLICY"
    fi
    PREDICTIONS=$(mktemp "$DATA_DIR/.prediction.XXXXXXXX")
    trap 'rm -f "$PREDICTIONS"' EXIT HUP INT TERM
    python -m oi_ai.runtime --db "$DB_PATH" predict "$@" > "$PREDICTIONS"
    mv "$PREDICTIONS" "$DATA_DIR/last-prediction.json"
fi
