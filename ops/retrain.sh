#!/bin/bash
set -euo pipefail

MONTH=${1:?YYYY-MM 形式で終了した開催月を指定してください}
DATA_DIR=${OI_DATA_DIR:-/data}
RAW_DIR=$DATA_DIR/raw
MODEL_DIR=$DATA_DIR/models/candidate-$MONTH

if [ -e "$MODEL_DIR" ]; then
    printf '%s\n' "既存の候補モデルがあります: $MODEL_DIR" >&2
    exit 1
fi
python -m oi_ai.ingest download "$MONTH" --cache "$RAW_DIR"
python -m oi_ai.ingest download "$MONTH" --kind odds --cache "$RAW_DIR"
python -m oi_ai.ingest import --race "$RAW_DIR"/*-race.zip --odds "$RAW_DIR"/*-odds.zip --output "$DATA_DIR/oi.csv"
python -m oi_ai.runtime --db "$DATA_DIR/oi-paper.sqlite" export "$DATA_DIR/snapshots.csv"
python -m oi_ai.runtime --db "$DATA_DIR/oi-paper.sqlite" export-cards "$DATA_DIR/racecards.csv"
python -m oi_ai.train "$DATA_DIR/oi.csv" --snapshots "$DATA_DIR/snapshots.csv" --racecards "$DATA_DIR/racecards.csv" \
    --walk-forward-folds 3 --out "$MODEL_DIR"
