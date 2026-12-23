"""Embed every chunk text jitui.Memory will ask for (same chunking/text formula as jitui.Memory.__init__) + every question text,
deduplicated by sha1, via SiliconFlow BAAI/bge-m3 API (same model Jitui was designed with; replaces local CPU bge-m3 and the earlier
doubao attempt, user's choice 2026-11-27). Vectors L2-normalised, float16, 1024-dim.
Store: emb_sf/vecs.f16 (memmap rows) + emb_sf/index.tsv (sha1 \t row). Resumable. Usage: python embed.py [workers=8] [batch=32]"""
import json, os, sys, glob, hashlib, threading, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf as ark
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
CH, OV = 500, 64
def chunks(t):
    if len(t) <= CH: return [t]
    out, s = [], 0
    while True:
        out.append(t[s:s + CH])
        if s + CH >= len(t): break
        s += CH - OV
    return out
def conv_texts(c):
    for s in c['sessions']:
        for t in s['turns']:
            base = f"{t['speaker']}: {t['text']}"; date = s['date'][:10] if s['date'] else ''
            cs = chunks(base); cs = cs[:1] if t['role'] == 'assistant' else cs[:4]
            for x in cs: yield f'{x} {date}' if date else x
    for q in c['questions']: yield q['question']
DIM = 1024
ED = 'emb_sf'
def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8; bs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(f'{W}/{ED}', exist_ok=True)
    need = {}
    only = set(os.environ.get('LME_QIDS', '').split(',')) - {''}
    for fn in sorted(glob.glob(f'{W}/convs/q*.json')):
        if only and os.path.basename(fn)[:-5] not in only: continue
        for x in conv_texts(json.load(open(fn))):
            h = hashlib.sha1(x.encode()).hexdigest()
            if h not in need: need[h] = x
    idx = {}
    if os.path.exists(f'{W}/{ED}/index.tsv'):
        for l in open(f'{W}/{ED}/index.tsv'):
            h, r = l.split('\t'); idx[h] = int(r)
    todo = [(h, x) for h, x in need.items() if h not in idx]
    total = len(need)
    print('unique texts', total, 'done', len(idx), 'todo', len(todo), flush=True)
    cap = 300000   # fixed capacity (all 500 haystacks: ~250K unique texts)
    mm = np.memmap(f'{W}/{ED}/vecs.f16', dtype=np.float16, mode='r+' if os.path.exists(f'{W}/{ED}/vecs.f16') else 'w+', shape=(max(cap, 1), DIM))
    if mm.shape[0] < cap: raise SystemExit('memmap too small')
    lk = threading.Lock(); nxt = [max(idx.values()) + 1 if idx else 0]
    f_idx = open(f'{W}/{ED}/index.tsv', 'a'); t0 = time.time(); done = [0]; models = set()
    def work(batch):
        try: vecs, model = ark.embed([x for _, x in batch])
        except Exception as e: print('BATCHFAIL', repr(e)[:200], flush=True); return
        v = np.asarray(vecs, dtype=np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        with lk:
            models.add(model); r0 = nxt[0]; nxt[0] += len(batch)
            mm[r0:r0 + len(batch)] = v.astype(np.float16)
            for k, (h, _) in enumerate(batch): f_idx.write(f'{h}\t{r0 + k}\n')
            done[0] += len(batch)
            if done[0] % (bs * 20) < bs:
                mm.flush(); f_idx.flush()
                el = time.time() - t0; print(f'{done[0]}/{len(todo)} {el:.0f}s eta {el / done[0] * (len(todo) - done[0]):.0f}s {ark.STATS}', flush=True)
    batches = [todo[i:i + bs] for i in range(0, len(todo), bs)]
    with ThreadPoolExecutor(nw) as ex: list(ex.map(work, batches))
    mm.flush(); f_idx.close()
    print('EMBDONE', models, ark.STATS, f'{time.time() - t0:.0f}s', flush=True)
if __name__ == '__main__': main()
