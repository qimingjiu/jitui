"""Jitui (鸡腿) memory core. Paper sources for each part: see DESIGN.md.
Input: convs/<bench>/<conv>.json (prep_data.py). Optional LLM notes: notes/<bench>/<conv>.json (ingest by an LLM, cached).
Never reads gold/. Embeddings: local bge-m3 server (127.0.0.1:7999), cached by sha1(text)."""
import json, os, re, math, hashlib, pickle, datetime, urllib.request
from collections import Counter, defaultdict
import numpy as np

R = os.environ.get('JITUI_ROOT', './data')
EMB_URL = os.environ.get('JITUI_EMB', 'http://127.0.0.1:7999/v1/embeddings')
CH, OV = 500, 64                    # chunking (Twig v2 / BEAM-style 500-char windows)
POOL, RRF_K = 50, 60                # candidate pool per arm, RRF constant (Cormack et al. 2009)
STOP = set('a an the and or of to in on for with is are was were be been i me my you your we our it this that what which who when where how did do does have has had at by from as about can could would should will there their they them any some all into than then so if not no'.split())

def tok(s): return [w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower()) if w not in STOP and len(w) > 1]

# ---------------- embeddings ----------------
class Emb:
    def __init__(self, bench):
        self.path = f'{R}/embcache/{bench}.pkl'; os.makedirs(f'{R}/embcache', exist_ok=True)
        self.c = pickle.load(open(self.path, 'rb')) if os.path.exists(self.path) else {}
        self.dirty = 0
    def preload_twig(self, fn):   # reuse Twig v2 bge-m3 vectors (identical model and text) -> no recompute
        if not os.path.exists(fn): return
        for k, v in json.load(open(fn)).items():
            h = k.split(':', 1)[1]
            if h not in self.c: self.c[h] = np.asarray(v, dtype=np.float32)
    def get(self, texts, bs=32):
        hs = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        need = [(h, t) for h, t in dict(zip(hs, texts)).items() if h not in self.c]
        for i in range(0, len(need), bs):
            part = need[i:i + bs]
            req = urllib.request.Request(EMB_URL, data=json.dumps({'input': [t for _, t in part]}).encode(), headers={'Content-Type': 'application/json'})
            d = json.load(urllib.request.urlopen(req, timeout=600))['data']
            for (h, _), e in zip(part, d): self.c[h] = np.asarray(e['embedding'], dtype=np.float32)
            self.dirty += len(part)
            if self.dirty >= 256: self.save()
        self.save()
        return np.stack([self.c[h] for h in hs])
    def save(self):
        if self.dirty: pickle.dump(self.c, open(self.path + '.tmp', 'wb')); os.replace(self.path + '.tmp', self.path); self.dirty = 0

def chunks(t):
    if len(t) <= CH: return [t]
    out, s = [], 0
    while True:
        out.append(t[s:s + CH])
        if s + CH >= len(t): break
        s += CH - OV
    return out

# ---------------- BM25 ----------------
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.tf = [Counter(tok(d)) for d in docs]; self.dl = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.dl) / max(1, len(self.dl)); self.k1, self.b = k1, b
        df = Counter(w for t in self.tf for w in t); n = len(docs)
        self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}
    def scores(self, q):
        qs = set(tok(q)); s = np.zeros(len(self.tf))
        for i, t in enumerate(self.tf):
            v = 0.0
            for w in qs:
                f = t.get(w)
                if f: v += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
            s[i] = v
        return s

# ---------------- question-style routing (from question text only) ----------------
RE_ORDER = re.compile(r"\b(in (what|which|the) order|order(ed)?\b|sequence|chronolog|timeline|step[- ]by[- ]step progression|mention only)", re.I)
RE_SUMM = re.compile(r"\b(summar|overview|recap|walk me through|comprehensive (account|picture|review)|my journey|how (has|have|did) .{0,60}(evolv|develop|progress|chang)|over the course|throughout our)", re.I)
RE_AGG = re.compile(r"\b(across (my|our|all|the|these|different)?\s*(conversations|sessions|requests|chats|discussions)|how many (different|distinct|total)|in total|all the (different )?\w+ (i|we) (mentioned|discussed|tried|used))", re.I)
RE_TEMP = re.compile(r"\b(how many (days|weeks|months|years)|how long (between|after|before|ago|did|had|have)|what (date|day|month)|when (did|was|is|do|will)|which .{0,40}(first|earlier|later|before|after)|(days|weeks|months) (passed|between|before|after))", re.I)
# v4 routing (Claude audit B1, 2026-11-04): explicit order phrasing only; a summary request that mentions a timeline stays a summary.
V4 = False   # set True by `build.py v4`
RE_ORDER4 = re.compile(r"\b(in (what|which) order|(the )?(order|sequence) in which|in (the )?order (i|we|they|you)|chronological(ly)? order|list\b.{0,60}\bchronologically|order of (the |my )?\w+|sequence of|step[- ]by[- ]step progression|mention only)", re.I)
RE_SUMM4 = re.compile(r"\b(summar|overview|recap|comprehensive (account|picture|review|summary)|my journey)", re.I)
RE_EVOL4 = re.compile(r"\bhow (has|have) .{0,60}(evolv|develop|progress)|over the course|throughout our|walk me through", re.I)
def route(q):
    if q.get('options'): return 'mc'
    t = q['question']
    if V4:
        if RE_SUMM4.search(t) and not RE_ORDER4.search(t): return 'summary'
        if RE_ORDER4.search(t): return 'order'
        if RE_EVOL4.search(t): return 'summary'
    else:
        if RE_ORDER.search(t): return 'order'
        if RE_SUMM.search(t): return 'summary'
    if RE_AGG.search(t): return 'aggregate'
    if RE_TEMP.search(t): return 'temporal'
    return 'fact'

MONTHS = {m: i + 1 for i, m in enumerate('january february march april may june july august september october november december'.split())}
def parse_date(s):
    if not s: return None
    for f in ('%Y-%m-%d', '%Y/%m/%d (%a) %H:%M', '%I:%M %p on %d %B, %Y', '%I:%M %p on %d %b, %Y'):
        try: return datetime.datetime.strptime(s.strip(), f)
        except Exception: pass
    m = re.search(r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})', s)
    return datetime.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

def time_window(q):
    """time-aware query expansion (LongMemEval, Wu et al. 2025): infer a coarse date window from the question text."""
    t = q['question'].lower(); qd = parse_date(q.get('qdate'))
    mm = [MONTHS[m] for m in MONTHS if re.search(r'\b' + m + r'\b', t)]
    if mm: return ('months', set(mm))
    if qd:
        rel = [(r'yesterday', 1), (r'last week|a week ago|past week', 7), (r'(\d+|two|three|four) weeks? ago', 28), (r'last month|a month ago|past month', 31),
               (r'(\d+|two|three) months? ago', 100), (r'last weekend', 9), (r'(\d+|few|two|three) days? ago', 10)]
        for p, d in rel:
            if re.search(p, t): return ('range', (qd - datetime.timedelta(days=d + 7), qd))
    return None

# ---------------- memory ----------------
class Memory:
    def __init__(self, conv, emb, notes=None):
        self.conv, self.emb, self.notes = conv, emb, notes
        self.turns = []
        for s in conv['sessions']:
            for t in s['turns']:
                self.turns.append(dict(t, sid=s['sid'], date=s['date'], dt=parse_date(s['date'])))
        self.by_sid = defaultdict(list)
        for i, t in enumerate(self.turns): self.by_sid[t['sid']].append(i)
        self.sorder = {s['sid']: k for k, s in enumerate(conv['sessions'])}
        # chunk embeddings (max-chunk scoring per turn). BEAM: every chunk (Twig v2 cache reuse). Others (CPU cost cap): user turns <=4 chunks, assistant turns 1 chunk; BM25 still sees full text
        texts, owner = [], []
        for i, t in enumerate(self.turns):
            base = t.get('emb_text') or f"{t['speaker']}: {t['text']}"
            date = t.get('emb_date') or (t['date'][:10] if t['date'] else '')
            cs = chunks(base)
            if 'emb_text' not in t: cs = cs[:1] if t['role'] == 'assistant' else cs[:4]
            for c in cs: texts.append(f'{c} {date}' if date else c); owner.append(i)
        self.ctext = texts
        self.cvec = (np.zeros((len(texts), 1024), np.float32) if NODENSE else emb.get(texts)) if texts else np.zeros((0, 1024), np.float32); self.owner = np.array(owner)
        self.bm = BM25([t['text'] for t in self.turns])
        # extractive timeline: one gist per user-side turn, in session order (TReMu/THEANINE timeline idea, cheap version)
        self.tl = []
        for s in conv['sessions']:
            for t in s['turns']:
                if t['role'] in ('assistant',): continue
                g = re.sub(r'```.*?```', ' [code] ', t['text'], flags=re.S); g = re.sub(r'\s+', ' ', g).strip()
                lim = 160 if conv['bench'] in ('locomo', 'lme') else 240
                if t['role'] == 'system': lim = 300
                if g: self.tl.append({'sid': s['sid'], 'date': s['date'], 'tid': t['tid'], 'gidx': t.get('gidx'), 'who': t['speaker'],
                                      'gist': g[:lim] + ('…' if len(g) > lim else '')})

    def visible(self, i, q):
        e = q.get('end'); return e is None or self.turns[i].get('gidx', -1) <= e

    def retrieve(self, q, k=20, cap=5, hyde=None):
        qtext = q['question'] + ((' ' + hyde) if hyde else '')
        qv = self.emb.get([qtext])[0]
        n = len(self.turns)
        tv = np.full(n, -9.0)
        if len(self.owner):
            np.maximum.at(tv, self.owner, self.cvec @ qv)
        bs = self.bm.scores(qtext)
        vis = np.array([self.visible(i, q) for i in range(n)])
        tv[~vis] = -9; bs[~vis] = -1
        rv = [] if NODENSE else [i for i in np.argsort(-tv)[:POOL] if tv[i] > -9]; rb = [i for i in np.argsort(-bs)[:POOL] if bs[i] > 0]
        sc = defaultdict(float)
        for r, i in enumerate(rv): sc[i] += 1 / (RRF_K + r + 1)
        for r, i in enumerate(rb): sc[i] += 1 / (RRF_K + r + 1)
        tw = time_window(q)
        if tw:   # soft boost inside the inferred window
            for i in list(sc):
                dt = self.turns[i]['dt']
                if dt and ((tw[0] == 'months' and dt.month in tw[1]) or (tw[0] == 'range' and tw[1][0] <= dt <= tw[1][1])): sc[i] *= 1.25
        ranked = sorted(sc, key=lambda i: -sc[i])
        out, per, skipped = [], Counter(), []
        for i in ranked:   # session cap for diversity across time strata
            if per[self.turns[i]['sid']] < cap: out.append(i); per[self.turns[i]['sid']] += 1
            else: skipped.append(i)
            if len(out) >= k: break
        for i in skipped:
            if len(out) >= k: break
            out.append(i)
        return sorted(out, key=lambda i: (self.sorder[self.turns[i]['sid']], self.turns[i]['tid']))

    def frag(self, i):
        """round-level fragment: the hit turn plus a short slice of its partner turn (user<->assistant)."""
        t = self.turns[i]; ids = self.by_sid[t['sid']]; pos = ids.index(i)
        cap = 1200 if t['role'] == 'assistant' else 3000
        body = t['text'] if len(t['text']) <= cap else t['text'][:cap] + f' …[truncated, {len(t["text"])} chars]'
        extra = ''
        if t['role'] == 'user' and pos + 1 < len(ids) and self.turns[ids[pos + 1]]['role'] == 'assistant' and self.conv['bench'] != 'locomo':
            a = self.turns[ids[pos + 1]]['text']; extra = f'\n    ↳ assistant reply (start): {a[:400]}' + ('…' if len(a) > 400 else '')
        elif t['role'] == 'assistant' and pos > 0 and self.turns[ids[pos - 1]]['role'] == 'user':
            u = self.turns[ids[pos - 1]]['text']; extra = f'\n    ↳ in reply to user: {u[:300]}' + ('…' if len(u) > 300 else '')
        d = (t['date'] or '')
        return f"[{d} · session {t['sid']} #{t['tid']}] {t['speaker']}: {body}{extra}"

    def pack(self, q, hyde=None):
        r = route(q)
        if r == 'order':   k, cap = 14, 2
        elif r == 'summary': k, cap = 16, 3
        elif r == 'aggregate': k, cap = 20, 3
        else:              k, cap = 20, 5
        hits = self.retrieve(q, k=k, cap=cap, hyde=hyde)
        p = {'route': r, 'snippets': [f"{self.turns[i]['sid']}#{self.turns[i]['tid']}" for i in hits],
             'timeline': r in ('order', 'summary', 'aggregate', 'temporal'), 'notes': []}
        if self.notes:
            p['notes'] = self.select_notes(q, r, hits)
        return p

    def select_notes(self, q, r, hits):
        """LLM ingest layer (if cached): session summaries (LoCoMo/MemoryBank), dated events (TReMu), fact table with supersession (MemoryLACE/Mem0/PersonaMem)."""
        N = self.notes; ids = []
        end = q.get('end')
        def ok(sid):   # PersonaMem protocol: a question may only see sessions that end at or before its end_index
            if end is None: return True
            ix = self.by_sid.get(sid)
            return bool(ix) and all(self.turns[i].get('gidx', 0) <= end for i in ix)
        if r in ('order', 'summary', 'aggregate', 'mc'):
            ids += [f"sum:{s['sid']}" for s in N.get('sessions', []) if ok(s['sid'])]
            if N.get('global_summary') and end is None: ids.append('global')
        hs = {self.turns[i]['sid'] for i in hits}
        ids += [f"sum:{s['sid']}" for s in N.get('sessions', []) if s['sid'] in hs and ok(s['sid']) and f"sum:{s['sid']}" not in ids]
        facts = [f for f in N.get('facts', [])]
        if facts:
            bm = BM25([f"{f.get('entity','')} {f.get('attribute','')} {f.get('value','')}" for f in facts]).scores(q['question'])
            top = [i for i in np.argsort(-bm)[:15] if bm[i] > 0]
            # keep whole update chains for the chosen keys
            keys = {(facts[i].get('entity'), facts[i].get('attribute')) for i in top}
            ids += [f'fact:{j}' for j, f in enumerate(facts) if (f.get('entity'), f.get('attribute')) in keys and ok(f.get('sid'))][:40]
        return ids

    def render_timeline(self, end=None, sids=None):
        out, last = [], None
        for n, e in enumerate(self.tl):
            if end is not None and e['gidx'] is not None and e['gidx'] > end: break
            if sids is not None and e['sid'] not in sids: continue
            if e['sid'] != last: out.append(f"— session {e['sid']}" + (f" ({e['date']})" if e['date'] else '')); last = e['sid']
            out.append(f"  T{n+1} {e['who']}: {e['gist']}")
        return '\n'.join(out)

# ======================================================================================
# v2 (2026-11-04). Additive: v1 code paths above are unchanged (v1 packs stay reproducible).
# Paper sources per component: DESIGN.md §v2.
# ======================================================================================
NUMW = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'few': 3, 'couple of': 2}
WD = 'monday tuesday wednesday thursday friday saturday sunday'.split()
def _fmt(d): return f'{d.day} {d.strftime("%B %Y")}'
def date_hints(text, dt):
    """Resolve relative time expressions against the session (mention) date: event time != mention time (TReMu 2502.01630; Zep bi-temporal 2501.13956)."""
    if not dt: return []
    t = text.lower(); out = []; D = datetime.timedelta
    def add(phrase, val):
        if (phrase, val) not in out: out.append((phrase, val))
    for p, f in [(r'\byesterday\b', lambda: _fmt(dt - D(1))), (r'\blast night\b', lambda: _fmt(dt - D(1))), (r'\btoday\b|\bthis morning\b|\btonight\b', lambda: _fmt(dt)),
                 (r'\btomorrow\b', lambda: _fmt(dt + D(1))),
                 (r'\blast week\b|\ba week ago\b', lambda: f'the week before {_fmt(dt)}'), (r'\bnext week\b', lambda: f'the week after {_fmt(dt)}'),
                 (r'\blast weekend\b|\bthis past weekend\b', lambda: f'the weekend before {_fmt(dt)} ({_fmt(dt - D((dt.weekday() + 2) % 7 or 7))})'),
                 (r'\blast month\b|\ba month ago\b', lambda: (dt.replace(day=1) - D(1)).strftime('%B %Y')),
                 (r'\bnext month\b', lambda: (dt.replace(day=28) + D(5)).strftime('%B %Y')),
                 (r'\blast year\b|\ba year ago\b', lambda: str(dt.year - 1)), (r'\bthis year\b', lambda: str(dt.year)), (r'\bnext year\b', lambda: str(dt.year + 1))]:
        m = re.search(p, t)
        if m: add(m.group(0), f())
    for m in re.finditer(r'\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|few|couple of)\s+(day|week|month|year)s?\s+ago\b', t):
        n = int(m.group(1)) if m.group(1).isdigit() else NUMW[m.group(1)]; u = m.group(2)
        if u == 'day': v = _fmt(dt - D(n))
        elif u == 'week': v = f'about {_fmt(dt - D(7 * n))}'
        elif u == 'month':
            y, mo = dt.year, dt.month - n
            while mo <= 0: mo += 12; y -= 1
            v = datetime.date(y, mo, 1).strftime('%B %Y')
        else: v = str(dt.year - n)
        add(m.group(0), v)
    for m in re.finditer(r'\blast (' + '|'.join(WD) + r')\b', t):
        k = WD.index(m.group(1)); back = (dt.weekday() - k) % 7 or 7; add(m.group(0), _fmt(dt - D(back)))
    return out[:5]

QSTOP = set('tell know remember recall mentioned mention mentions specific specifically conversation conversations session sessions chat chats discuss discussed discussion talk talked earlier previously ever exactly detail details information please also like kind type types thing things use used using one many much different describe explain give list provide share wa did does done get got make made want wanted would could should might any every across throughout over course order brought bring up aspects aspect total number times time'.split())
def _stem(w): return w[:5] if len(w) > 5 else w

def _role_ok(t, asks_assistant):
    return t['role'] != 'assistant' or asks_assistant

RER_URL = os.environ.get('JITUI_RER', 'http://127.0.0.1:7998/rerank')
RER_POOL = int(os.environ.get('JITUI_RER_POOL', '30'))
NODENSE = bool(os.environ.get('JITUI_NODENSE'))   # ablation: no vectors anywhere in retrieval (BM25 -> rerank)   # 50 measured ~26 s/query on 4 vCPU -> 30
class Rer:
    """Cross-encoder reranker client (bge-reranker-v2-m3, local CPU server rersrv.py), scores cached by sha1(query, text)."""
    def __init__(self, bench):
        self.path = f'{R}/embcache/{bench}.rer.pkl'
        self.c = pickle.load(open(self.path, 'rb')) if os.path.exists(self.path) else {}
        self.secs = 0.0; self.pairs = 0; self.calls = 0
    def score(self, query, texts):
        hs = [hashlib.sha1((query + '\x00' + t).encode()).hexdigest() for t in texts]
        need = [(h, t) for h, t in dict(zip(hs, texts)).items() if h not in self.c]
        if need:
            req = urllib.request.Request(RER_URL, data=json.dumps({'query': query, 'texts': [t for _, t in need]}).encode(), headers={'Content-Type': 'application/json'})
            d = json.load(urllib.request.urlopen(req, timeout=1800))
            for (h, _), v in zip(need, d['scores']): self.c[h] = v
            self.secs += d['secs']; self.pairs += len(need); self.calls += 1
            pickle.dump(self.c, open(self.path + '.tmp', 'wb')); os.replace(self.path + '.tmp', self.path)
        return [self.c[h] for h in hs]

class MemoryV2(Memory):
    """v2 query side. Same index as v1 (L0-L3 + optional L4 notes)."""
    def __init__(self, conv, emb, notes=None):
        super().__init__(conv, emb, notes)
        self.tl_of = {}   # turn index -> timeline number (1-based)
        key = {(t['sid'], t['tid']): i for i, t in enumerate(self.turns)}
        for n, e in enumerate(self.tl): self.tl_of[key[(e['sid'], e['tid'])]] = n + 1
        self.tok_sets = [set(_stem(w) for w in tok(t['text'])) for t in self.turns]
        # lifecycle chains over the fact table (MemoryLACE 2609.03201): group by entity+attribute, ordered by session order; latest recomputed here
        self.chains = []
        if notes and notes.get('facts'):
            g = defaultdict(list)
            for j, f in enumerate(notes['facts']):
                g[(str(f.get('entity', '')).strip().lower(), str(f.get('attribute', '')).strip().lower())].append(j)
            for k, js in g.items():
                js.sort(key=lambda j: (self.sorder.get(notes['facts'][j].get('sid'), 10**6), j))
                self.chains.append(js)

    def scores_all(self, q, hyde=None):
        qtext = q['question'] + ((' ' + hyde) if hyde else '')
        n = len(self.turns)
        tv = np.full(n, -9.0)
        if len(self.owner) and not NODENSE: np.maximum.at(tv, self.owner, self.cvec @ self.emb.get([qtext])[0])
        bs = self.bm.scores(qtext)
        vis = np.array([self.visible(i, q) for i in range(n)]); tv[~vis] = -9; bs[~vis] = -1
        sc = np.zeros(n)
        for r, i in enumerate(np.argsort(-tv)):
            if tv[i] > -9: sc[i] += 1 / (RRF_K + r + 1)
        for r, i in enumerate(np.argsort(-bs)):
            if bs[i] > 0: sc[i] += 1 / (RRF_K + r + 1)
        sc[~vis] = 0
        return sc

    def focus(self, q, hyde=None, n=28):
        """Complete relevance-filtered chronology for order questions: the n user-side turns most related to the question's topic,
        listed in conversation order as TIMELINE numbers (BEAM 2510.27246 error analysis; MemStrata 2610.05343 time-strata admission;
        ES-Mem 2601.07582 / SeCom 2502.05589 segmentation is done by the reader over this list)."""
        sc = self.scores_all(q, hyde)
        cand = [i for i in np.argsort(-sc) if sc[i] > 0 and i in self.tl_of][:n]
        return sorted(self.tl_of[i] for i in cand)

    def evidence(self, q, hits):
        """Retrieval-confidence flag: share of the question's content terms found in the retrieved user-side text
        (abstention needs an explicit 'no direct evidence' signal: LongMemEval 2410.10813 abstention; LoCoMo 2402.17753 adversarial)."""
        qt = q['question']
        asks_assistant = bool(re.search(r"\b(you|your)\b.{0,40}\b(suggest|recommend|said|told|mention|propos|advis|gave|provided|explain)", qt, re.I))
        key = [w for w in dict.fromkeys(tok(qt)) if w not in QSTOP]
        if not key: return None
        have = set()
        for i in hits:
            if _role_ok(self.turns[i], asks_assistant): have |= self.tok_sets[i]
        miss = [w for w in key if _stem(w) not in have]
        cov = 1 - len(miss) / len(key)
        if cov < 0.67: return f"low (no retrieved {'message' if asks_assistant else 'user message'} mentions: {', '.join(miss[:6])})"
        if miss and False: return f"partial (not found in retrieved {'messages' if asks_assistant else 'user messages'}: {', '.join(miss[:6])})"
        return None

    def retrieve_v2(self, q, k=20, cap=5, hyde=None, rer=None):
        """v1 hybrid (BM25 + dense, pool 50 each, RRF k=60, time-window boost) -> cross-encoder rerank of the top RER_POOL fused turns
        (monoBERT, Nogueira & Cho 2019; bge-reranker-v2-m3 / BGE M3 2402.03216) -> session cap -> top k, chronological.
        Reranker input per turn: its best-matching chunk (max dense cosine), same 500-char unit the index embeds."""
        qtext = q['question'] + ((' ' + hyde) if hyde else '')
        n = len(self.turns)
        if NODENSE:   # chunk score = query-token overlap (for reranker chunk choice only); dense list dropped from fusion below
            qt = set(re.findall(r'\w+', qtext.lower()))
            cs = np.array([len(qt & set(re.findall(r'\w+', c.lower()))) for c in self.ctext], dtype=np.float32) if len(self.owner) else np.zeros(0)
        else:
            qv = self.emb.get([qtext])[0]
            cs = self.cvec @ qv if len(self.owner) else np.zeros(0)
        tv = np.full(n, -9.0)
        if len(self.owner): np.maximum.at(tv, self.owner, cs)
        bs = self.bm.scores(qtext)
        vis = np.array([self.visible(i, q) for i in range(n)]); tv[~vis] = -9; bs[~vis] = -1
        rv = [i for i in np.argsort(-tv)[:POOL] if tv[i] > -9]; rb = [i for i in np.argsort(-bs)[:POOL] if bs[i] > 0]
        sc = defaultdict(float)
        for r_, i in enumerate(rv): sc[i] += 1 / (RRF_K + r_ + 1)
        for r_, i in enumerate(rb): sc[i] += 1 / (RRF_K + r_ + 1)
        tw = time_window(q)
        if tw:
            for i in list(sc):
                dt = self.turns[i]['dt']
                if dt and ((tw[0] == 'months' and dt.month in tw[1]) or (tw[0] == 'range' and tw[1][0] <= dt <= tw[1][1])): sc[i] *= 1.25
        fused = sorted(sc, key=lambda i: -sc[i])
        self._rrf = sc
        if rer is not None and fused:
            pool = fused[:RER_POOL]
            best = {}
            for ci, (o, v) in enumerate(zip(self.owner, cs)):
                if o in sc and (o not in best or v > best[o][0]): best[o] = (v, ci)
            texts = []
            for i in pool:
                t = self.turns[i]
                body = (t.get('emb_text') or f"{t['speaker']}: {t['text']}")
                cks = chunks(body)
                if i in best:   # map chunk index back to this turn's chunk list
                    first = int(np.where(self.owner == i)[0][0]); j = best[i][1] - first
                    body = cks[j] if 0 <= j < len(cks) else cks[0]
                else: body = cks[0]
                texts.append(f"[{(t['date'] or '')[:10]}] {body}")
            rs = rer.score(q['question'], texts)   # question only: HyDE text is hypothetical (may hallucinate specifics); it already shapes the candidate pool
            self._rer = dict(zip(pool, rs))
            ranked = [i for _, i in sorted(zip(rs, pool), key=lambda x: -x[0])] + fused[RER_POOL:]
        else:
            self._rer = {}; ranked = fused
        out, per, skipped = [], Counter(), []
        for i in ranked:
            if per[self.turns[i]['sid']] < cap: out.append(i); per[self.turns[i]['sid']] += 1
            else: skipped.append(i)
            if len(out) >= k: break
        for i in skipped:
            if len(out) >= k: break
            out.append(i)
        return sorted(out, key=lambda i: (self.sorder[self.turns[i]['sid']], self.turns[i]['tid'])), [i for i in ranked if i in set(out)]

    def pack_v2(self, q, hyde=None, rer=None):
        r = route(q)
        k, cap = {'order': (14, 2), 'summary': (16, 3), 'aggregate': (20, 3)}.get(r, (20, 5))
        hits, rank = self.retrieve_v2(q, k=k, cap=cap, hyde=hyde, rer=rer)
        p = {'route': r, 'snippets': [f"{self.turns[i]['sid']}#{self.turns[i]['tid']}" for i in hits],
             'timeline': r in ('order', 'summary', 'aggregate', 'temporal'), 'notes': [], 'focus': [], 'evidence': None}
        if r == 'order': p['focus'] = self.focus(q, hyde, n=40 if V4 else 28)   # v4: wider whole-conversation candidate list
        if r in ('fact', 'temporal', 'aggregate'): p['evidence'] = self.evidence(q, hits)
        if self.notes: p['notes'] = self.select_notes_v2(q, r, rank)
        return p

    def select_notes_v2(self, q, r, rank):
        """Raw-first routing (True Memory 2605.04897; ReadAgent 2402.09727 gists lose facts; SGMem 2509.21212 raw + generated):
        whole-conversation notes only for order/summary/aggregate/mc; fact/temporal get the summaries of the top hit sessions + matching fact chains."""
        N = self.notes; ids = []; end = q.get('end')
        def ok(sid):
            if end is None: return True
            ix = self.by_sid.get(sid); return bool(ix) and all(self.turns[i].get('gidx', 0) <= end for i in ix)
        if r in ('order', 'summary', 'aggregate', 'mc'):
            ids += [f"sum:{s['sid']}" for s in N.get('sessions', []) if ok(s['sid'])]
            if N.get('global_summary') and end is None: ids.append('global')
        else:
            seen = []
            for i in rank:
                sid = self.turns[i]['sid']
                if sid not in seen and ok(sid): seen.append(sid)
                if len(seen) >= 6: break
            ids += [f'sum:{s}' for s in seen]
        facts = N.get('facts', [])
        if facts and self.chains and end is None:
            bm = BM25([f"{f.get('entity','')} {f.get('attribute','')} {f.get('value','')}" for f in facts]).scores(q['question'])
            top = [j for j in np.argsort(-bm)[:10] if bm[j] > 0]
            chosen, rows = [], 0
            for j in top:
                c = next(ci for ci, js in enumerate(self.chains) if j in js)
                if c in chosen: continue
                if rows + len(self.chains[c]) > 24 and chosen: break
                chosen.append(c); rows += len(self.chains[c])
            ids += [f'chain:{c}' for c in chosen]
        elif facts:   # PersonaMem protocol: per-row facts filtered by end index (no latest marks)
            bm = BM25([f"{f.get('entity','')} {f.get('attribute','')} {f.get('value','')}" for f in facts]).scores(q['question'])
            ids += [f'fact:{j}' for j in np.argsort(-bm)[:15] if bm[j] > 0 and ok(facts[j].get('sid'))]
        return ids

    def frag2(self, i):
        """v2 round fragment. Partner-turn expansion lengths follow Twig v3's neighbour expansion (user partner 1500 chars, assistant partner 500)."""
        t = self.turns[i]; ids = self.by_sid[t['sid']]; pos = ids.index(i)
        cap = 1200 if t['role'] == 'assistant' else 3000
        body = t['text'] if len(t['text']) <= cap else t['text'][:cap] + f' …[truncated, {len(t["text"])} chars]'
        extra = ''
        if t['role'] == 'user' and pos + 1 < len(ids) and self.turns[ids[pos + 1]]['role'] == 'assistant':
            a = self.turns[ids[pos + 1]]['text']; extra = f'\n    ↳ assistant reply (start): {a[:500]}' + ('…' if len(a) > 500 else '')
        elif t['role'] == 'assistant' and pos > 0 and self.turns[ids[pos - 1]]['role'] == 'user':
            u = self.turns[ids[pos - 1]]['text']; extra = f'\n    ↳ in reply to user: {u[:1500]}' + ('…' if len(u) > 1500 else '')
        return f"[{t['date'] or ''} · session {t['sid']} #{t['tid']}] {t['speaker']}: {body}{extra}"

    def frag_v2(self, i):
        t = self.turns[i]; s = self.frag2(i)
        h = date_hints(t['text'], t['dt'])
        if h: s += '\n    ⟨dates, resolved against this session date: ' + ' · '.join(f"'{a}' = {b}" for a, b in h) + '⟩'
        return s

    def render_chain(self, c):
        """Lifecycle evidence unit: entity — attribute: v1 [sid·date] → v2 [sid·date]; LATEST = last in conversation order (MemoryLACE; Mem0 UPDATE; Zep invalidation)."""
        F = self.notes['facts']; js = self.chains[c]; f0 = F[js[0]]
        vals = [f"{F[j].get('value','')} [{F[j].get('sid','?')}{' · ' + F[j]['date'] if F[j].get('date') else ''}]" for j in js]
        head = f"{f0.get('entity','')} — {f0.get('attribute','')}: "
        return head + vals[0] if len(vals) == 1 else head + ' → '.join(vals) + f"  (LATEST in conversation order: {F[js[-1]].get('value','')})"
