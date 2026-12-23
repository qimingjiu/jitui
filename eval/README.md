# LongMemEval evaluation pipeline

Reproduces the v2 LongMemEval-S run. Every stage is resumable: rerunning
skips finished items.

## Setup

```bash
pip install numpy
export ARK_API_KEY=...          # reader + judge (Volcano Ark, kimi-k3.1-pro)
export SILICONFLOW_API_KEY=...  # BAAI/bge-m3 embeddings + bge-reranker-v2-m3
mkdir -p eval_run/data
# download longmemeval_s_cleaned.json from HF xiaowu0162/longmemeval-cleaned
# into eval_run/data/
bash eval/run_lme_v2.sh
```

Artifacts land in `eval_run/` (override with `LME_WORKDIR`): `convs/`,
`gold.jsonl`, `emb_sf/`, `packs_v2/`, `views_v2/`, `answers_v2.jsonl`,
`judgments_v2.jsonl`, `result_v2.json`.

## Stages

| Stage | Script | What |
|---|---|---|
| prep | `prep.py` | LME-S cleaned -> opaque conv files; gold labels kept out of convs, only in `gold.jsonl` |
| embed | `embed.py` | bge-m3 vectors for all turns (SiliconFlow API, cached) |
| build | `build_v2.py` (+ `build.py`) | hybrid BM25+dense RRF retrieval, rerank pool, question routing, packs |
| views | `views_v2.py` (+ `make_views_*.py`) | reader prompt views over packs |
| read/judge | `read_judge.py` | reader answers; judge uses the official LongMemEval anscheck prompt (`official/`, verbatim) |
| score | `score.py` | per-type / task-averaged / overall / abstention + retrieval recall |

Reader and judge never share gold: the reader sees only retrieved fragments,
the judge reads `gold.jsonl`.
