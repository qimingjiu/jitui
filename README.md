# 鸡腿 Jitui v2

Long-term memory for chat agents: LLM-written episode notes over raw messages,
hybrid retrieval (BM25 + bge-m3 dense, fused with RRF), cross-encoder rerank
(bge-reranker-v2-m3) of a capped pool, raw-first evidence with neighbour
context, question routing (aggregate / order / summary / temporal / fact),
episode polling for diversity, time-window anchors, and evidence-low marking.

## Benchmarks

LongMemEval (LME):

- **Full set overall: 0.936**
- 498-question paired subset: 0.972 (subset score, not the full-set number)

## Layout

- `jitui.py` — benchmark memory core (`MemoryV2`)
- `build_v2.py` — v2 context builder
- `views_v2.py` — evidence views / reading rules
- `jitui_srv.py` — live service (FastAPI): `GET /health`, `POST /ingest`,
  `POST /ingest_topics`, `POST /search`, `POST /forget`

## Service quick start

```bash
pip install fastapi uvicorn numpy jieba httpx sentence-transformers
JITUI_DB=./data/jitui.db uvicorn jitui_srv:app --host 127.0.0.1 --port 3008
```

Configuration is via environment variables (`JITUI_DB`, `JITUI_EMB_MODEL`,
`JITUI_RER_MODEL`, `JITUI_TOKEN`, LLM provider keys). No data is included;
the index is built from your own conversations.

## License

MIT
