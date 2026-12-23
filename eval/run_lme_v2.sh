#!/bin/bash
# LongMemEval-S v2 pipeline, resumable at every stage.
# Prereq: $LME_WORKDIR/data/longmemeval_s_cleaned.json (official HF xiaowu0162/longmemeval-cleaned)
# Env: ARK_API_KEY (reader/judge), SILICONFLOW_API_KEY (bge-m3 embed + rerank)
set -euo pipefail
cd "$(dirname "$0")"
export LME_WORKDIR="${LME_WORKDIR:-$PWD/../eval_run}"
mkdir -p "$LME_WORKDIR/data"
PY="${PYTHON:-python3}"
[ -f "$LME_WORKDIR/convs/q000.json" ] || $PY prep.py
$PY embed.py
for s in 0 1 2; do $PY build_v2.py $s/3 & done; wait
$PY views_v2.py
for i in 1 2; do LME_SUF=_v2 $PY read_judge.py read 8; done
for i in 1 2; do LME_SUF=_v2 $PY read_judge.py judge 8; done
LME_SUF=_v2 $PY score.py
