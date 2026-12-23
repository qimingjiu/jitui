"""Jitui v2 packs for LME-S (2026-11-27, second full run). Same index, embeddings (emb_sf bge-m3), hybrid BM25+dense RRF, time-window
boost and bge-reranker-v2-m3 (SiliconFlow, sha1-cached; v1 caches reused) as build.py / jitui.MemoryV2. Changes vs v1:
 A. Parent-turn expansion: a selected turn is given to the reader as the full original message (cap 6000 chars; longer messages keep the
    6000-char window around the region that best matches the question, marked …[cut]). Partner-turn excerpts as in v1 (500 / 1500).
 B. Budget: default k 20 -> 30 (session cap 5, rerank pool 40). Aggregation/counting questions (how many / how much / total / list / all …,
    excluding pure elapsed-time phrasing) k = 50, rerank pool 60, session round-robin over the ranked list (each session's best turn first,
    then second best, …) so every relevant session contributes.
 C. Temporal anchor: a relative time in the question ('four weeks ago', 'a couple of days ago', 'last Saturday', …) is resolved against the
    question date; up to 16 extra USER turns (best fused score first, up to 8 per session, nearest sessions first) from sessions dated in that window are added, and
    the reader line gets 'time anchor: … ≈ <date>'.
Writes packs_v2/<qid>.json (v1 packs/ untouched). Usage: python build_v2.py [shard=0/1]"""
import json, os, sys, glob, re, time, pickle, datetime
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
os.environ.setdefault('JITUI_ROOT', W)
import jitui, build
jitui.V4 = True
from jitui import route, chunks, tok, date_hints, parse_date, RRF_K, POOL

RE_AGG2 = re.compile(r"\bhow (many|much)\b|\btotal\b|\bin all\b|\baltogether\b|\bcombined\b|^(list|name)\b|\b(please|you) list\b|\blist (all|every)\b|\ball (the|of|my)\b|\bevery\b|\bsum\b|\baverage\b", re.I)
RE_ELAPSED = re.compile(r"\bhow (many|much) (time|days|weeks|months|years|hours)\b.{0,40}\b(ago|passed|elapsed|between|since|before|after|until|apart|when)\b"
                        r"|\bhow (many|much) (time|days|weeks|months|years)( have| had)? (passed|elapsed|gone by)", re.I)
def is_agg(q):
    t = q['question']; return bool(RE_AGG2.search(t)) and not RE_ELAPSED.search(t)

NUMW = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'a couple of': 2, 'couple of': 2, 'a few': 3, 'few': 3}
WD = 'monday tuesday wednesday thursday friday saturday sunday'.split()
def fmt(d): return f'{d.day} {d.strftime("%B %Y")}'
def anchor(q):
    """(phrase, target date, lo, hi) for the first relative time phrase in the question, resolved against the question date."""
    qd = parse_date(q.get('qdate')); t = q['question'].lower(); D = datetime.timedelta
    if not qd: return None
    qd = datetime.datetime(qd.year, qd.month, qd.day)
    m = re.search(r'\b(\d+|a couple of|couple of|a few|few|an?|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|week|month)s?\s+ago\b', t)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUMW[m.group(1)]; u = m.group(2)
        days = {'day': 1, 'week': 7, 'month': 30}[u] * n; slack = {'day': 2, 'week': 4, 'month': 12}[u] + (2 if 'few' in m.group(1) else 0)
        tg = qd - D(days); return (m.group(0), tg, tg - D(slack), tg + D(slack))
    m = re.search(r'\blast (' + '|'.join(WD) + r')\b', t)
    if m:
        k = WD.index(m.group(1)); back = (qd.weekday() - k) % 7 or 7; tg = qd - D(back); return (m.group(0), tg, tg - D(1), tg + D(1))
    for p, a, b in [(r'\byesterday\b', 1, 1), (r'\blast weekend\b|\bthis past weekend\b', 9, 1), (r'\blast week\b|\ba week ago\b|\bpast week\b', 13, 1),
                    (r'\blast month\b|\bpast month\b', 40, 1)]:
        m = re.search(p, t)
        if m: return (m.group(0), qd - D((a + b) // 2), qd - D(a), qd - D(b - 1) if b > 1 else qd)
    return None

def norm_tokens(s):
    s = re.sub(r'\b(\d+)(st|nd|rd|th)\b', r'\1', s.lower()); return set(re.findall(r'[a-z0-9]+', s)) - jitui.STOP

class MemoryV3(jitui.MemoryV2):
    def ranked_list(self, q, rer, pool_n):
        """= MemoryV2.retrieve_v2 scoring (hybrid RRF + time-window boost + cross-encoder on the top pool_n), full ranking returned."""
        qtext = q['question']; n = len(self.turns)
        qv = self.emb.get([qtext])[0]; cs = self.cvec @ qv if len(self.owner) else np.zeros(0)
        tv = np.full(n, -9.0)
        if len(self.owner): np.maximum.at(tv, self.owner, cs)
        bs = self.bm.scores(qtext)
        rv = [i for i in np.argsort(-tv)[:POOL] if tv[i] > -9]; rb = [i for i in np.argsort(-bs)[:POOL] if bs[i] > 0]
        sc = defaultdict(float)
        for r_, i in enumerate(rv): sc[i] += 1 / (RRF_K + r_ + 1)
        for r_, i in enumerate(rb): sc[i] += 1 / (RRF_K + r_ + 1)
        tw = jitui.time_window(q)
        if tw:
            for i in list(sc):
                dt = self.turns[i]['dt']
                if dt and ((tw[0] == 'months' and dt.month in tw[1]) or (tw[0] == 'range' and tw[1][0] <= dt <= tw[1][1])): sc[i] *= 1.25
        fused = sorted(sc, key=lambda i: -sc[i]); self._rrf = sc; self._cs = cs
        pool = fused[:pool_n]; best = {}
        for ci, (o, v) in enumerate(zip(self.owner, cs)):
            if o in sc and (o not in best or v > best[o][0]): best[o] = (v, ci)
        texts = []
        for i in pool:   # identical reranker input to v1 (so the v1 cache hits for the first 30)
            t = self.turns[i]; body = (t.get('emb_text') or f"{t['speaker']}: {t['text']}"); cks = chunks(body)
            if i in best:
                first = int(np.where(self.owner == i)[0][0]); j = best[i][1] - first; body = cks[j] if 0 <= j < len(cks) else cks[0]
            else: body = cks[0]
            texts.append(f"[{(t['date'] or '')[:10]}] {body}")
        rs = rer.score(q['question'], texts) if pool else []
        self._rer = dict(zip(pool, rs))
        return [i for _, i in sorted(zip(rs, pool), key=lambda x: -x[0])] + fused[pool_n:]

    def pack_v3(self, q, rer):
        r = route(q); agg = is_agg(q)
        if r in ('order', 'summary'): k, cap, pool_n = {'order': (14, 2), 'summary': (16, 3)}[r] + (30,)   # unchanged routes (none in LME-S practice)
        elif agg: k, cap, pool_n = 50, None, 60
        else: k, cap, pool_n = 30, 5, 40
        ranked = self.ranked_list(q, rer, pool_n)
        if agg:   # session round-robin over the top of the ranking
            cand = ranked[:max(2 * k, 100)]; bys = defaultdict(list); order = []
            for i in cand:
                s = self.turns[i]['sid']
                if s not in bys: order.append(s)
                bys[s].append(i)
            out = []; rnd = 0
            while len(out) < k and any(len(bys[s]) > rnd for s in order):
                for s in order:
                    if len(bys[s]) > rnd and len(out) < k: out.append(bys[s][rnd])
                rnd += 1
        else:
            out, per, skipped = [], Counter(), []
            for i in ranked:
                if per[self.turns[i]['sid']] < cap: out.append(i); per[self.turns[i]['sid']] += 1
                else: skipped.append(i)
                if len(out) >= k: break
            for i in skipped:
                if len(out) >= k: break
                out.append(i)
        anc = anchor(q); added = []
        if anc:
            _, tg, lo, hi = anc; have = set(out)
            win = [s for s in self.conv['sessions'] if (d := parse_date(s['date'])) and lo <= datetime.datetime(d.year, d.month, d.day) <= hi]
            win.sort(key=lambda s: abs((datetime.datetime(*parse_date(s['date']).timetuple()[:3]) - tg).days))
            for s in win:
                ids = self.by_sid[s['sid']]
                ids = sorted(ids, key=lambda i: (self.turns[i]['role'] == 'assistant', -self._rrf.get(i, 0), self.turns[i]['tid']))
                for i in [i for i in ids if i not in have and self.turns[i]['role'] != 'assistant'][:8]:
                    if len(added) < 16: added.append(i); have.add(i)
            out += added
        hits = sorted(set(out), key=lambda i: (self.sorder[self.turns[i]['sid']], self.turns[i]['tid']))
        p = {'route': r, 'agg': agg, 'k': k, 'snippets': [f"{self.turns[i]['sid']}#{self.turns[i]['tid']}" for i in hits],
             'anchored': [f"{self.turns[i]['sid']}#{self.turns[i]['tid']}" for i in added],
             'anchor': (f"'{anc[0]}' ≈ {fmt(anc[1])} (sessions {fmt(anc[2])} – {fmt(anc[3])})" if anc else None),
             'timeline': r in ('order', 'summary', 'aggregate', 'temporal') or agg, 'notes': [], 'focus': [], 'evidence': None}
        if r == 'order': p['focus'] = self.focus(q, None, n=40)
        if r in ('fact', 'temporal', 'aggregate'): p['evidence'] = self.evidence(q, hits)
        return p, ranked

    def body_full(self, i, q, cap=6000):
        t = self.turns[i]; x = t['text']
        if len(x) <= cap: return x
        qt = norm_tokens(q['question']); step = 500; best, bj = -1, 0
        for j in range(0, len(x), step):
            v = len(qt & norm_tokens(x[j:j + step]))
            if v > best: best, bj = v, j
        s = max(0, min(len(x) - cap, bj + step // 2 - cap // 2)); e = s + cap
        return ('…[cut] ' if s > 0 else '') + x[s:e] + (f' …[cut; message is {len(x)} chars]' if e < len(x) else '')

    def frag_v3(self, i, q):
        t = self.turns[i]; ids = self.by_sid[t['sid']]; pos = ids.index(i); body = self.body_full(i, q); extra = ''
        if t['role'] == 'user' and pos + 1 < len(ids) and self.turns[ids[pos + 1]]['role'] == 'assistant':
            a = self.turns[ids[pos + 1]]['text']; extra = f'\n    ↳ assistant reply (start): {a[:500]}' + ('…' if len(a) > 500 else '')
        elif t['role'] == 'assistant' and pos > 0 and self.turns[ids[pos - 1]]['role'] == 'user':
            u = self.turns[ids[pos - 1]]['text']; extra = f'\n    ↳ in reply to user: {u[:1500]}' + ('…' if len(u) > 1500 else '')
        s = f"[{t['date'] or ''} · session {t['sid']} #{t['tid']}] {t['speaker']}: {body}{extra}"
        h = date_hints(t['text'], t['dt'])
        if h: s += '\n    ⟨dates, resolved against this session date: ' + ' · '.join(f"'{a}' = {b}" for a, b in h) + '⟩'
        return s

class RerV2(build.RerAPI):
    def __init__(self, tag):
        super().__init__(tag)
        for f in glob.glob(f'{W}/rer_cache.sf[0-9].pkl'):   # reuse v1 scores
            for h, v in pickle.load(open(f, 'rb')).items(): self.c.setdefault(h, v)

def main():
    sh, nsh = (map(int, sys.argv[1].split('/')) if len(sys.argv) > 1 else (0, 1))
    os.makedirs(f'{W}/packs_v2', exist_ok=True)
    files = sorted(glob.glob(f'{W}/convs/q*.json'))
    only = set(os.environ.get('LME_QIDS', '').split(',')) - {''}
    if only: files = [f for f in files if os.path.basename(f)[:-5] in only]
    rer = RerV2(f'v2s{sh}'); emb = build.Emb(); t00 = time.time(); n = 0
    for k_, fn in enumerate(files):
        if k_ % nsh != sh: continue
        c = json.load(open(fn)); cid = c['conv_id']; outp = f'{W}/packs_v2/{cid}.json'
        if os.path.exists(outp): continue
        t0 = time.time(); m = MemoryV3(c, emb, None); q = c['questions'][0]
        p, ranked = m.pack_v3(q, rer)
        frags = {}
        for fid in p['snippets']:
            sid, tid = fid.rsplit('#', 1)
            i = next(i for i in m.by_sid[sid] if m.turns[i]['tid'] == int(tid)); frags[fid] = m.frag_v3(i, q)
        rank_ids = [f"{m.turns[i]['sid']}#{m.turns[i]['tid']}" for i in ranked[:100]]
        sids = {f.rsplit('#', 1)[0] for f in p['snippets']}
        if p.get('focus'):
            for nn in p['focus']: sids.add(m.tl[nn - 1]['sid'])
        P = {'conv_id': cid, 'bench': 'lme', 'version': 'v2(lme_full)', 'timeline': m.render_timeline(sids=sids), 'n_timeline': len(m.tl), 'frags': frags,
             'notes': {}, 'questions': [{'qid': q['qid'], 'question': q['question'], 'qdate': q['qdate'], 'options': None, 'pack': p, 'tl_upto': None}],
             'rank100': rank_ids, 'n_turns': len(m.turns)}
        json.dump(P, open(outp + '.tmp', 'w'), ensure_ascii=False); os.replace(outp + '.tmp', outp); n += 1
        if n % 10 == 0: rer.save()
        print(cid, p['route'], 'agg' if p['agg'] else '-', len(p['snippets']), 'snip', 'anc', len(p['anchored']), sum(len(v) for v in frags.values()), 'chars',
              f'{time.time()-t0:.1f}s pairs {rer.pairs} total {time.time()-t00:.0f}s', flush=True)
    rer.save(); print('BUILDDONE', n, f'{time.time()-t00:.0f}s', flush=True)
if __name__ == '__main__': main()
