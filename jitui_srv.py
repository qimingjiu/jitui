"""鸡腿 Jitui live memory service (a chat bot). Binds to 127.0.0.1 by default.

Design carried over from the benchmark system (DESIGN.md): LLM-written notes (episode summary + dated events + fact table
with supersession chains) over raw messages; hybrid retrieval BM25 + bge-m3 dense fused with RRF (k=60); cross-encoder
rerank (bge-reranker-v2-m3) of a capped pool; raw-first evidence with neighbour context; episode view (raw hits grouped
under their episode summary, v5b/v9 style); time-window boost for relative dates. Per-conversation isolation: every row
carries `conv` (group_<id> / private_<id>) and every query is scoped to exactly one conv.

Endpoints: GET /health, POST /ingest, POST /ingest_topics, POST /search, POST /forget.
"""
import os, re, json, math, time, sqlite3, threading, datetime, logging, traceback, hashlib
from collections import Counter, defaultdict
import numpy as np, jieba, httpx
from fastapi import FastAPI, Request, HTTPException

jieba.setLogLevel(logging.WARNING)
log = logging.getLogger('jitui'); logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

DB = os.environ.get('JITUI_DB', './data/jitui.db')
EMB_MODEL = os.environ.get('JITUI_EMB_MODEL', 'BAAI/bge-m3')
RER_MODEL = os.environ.get('JITUI_RER_MODEL', 'BAAI/bge-reranker-v2-m3')
TOKEN = os.environ.get('JITUI_TOKEN', '')
GAP_MIN = int(os.environ.get('JITUI_GAP_MIN', '30'))        # event segmentation: new episode after a 30-min silence
EP_MAX = int(os.environ.get('JITUI_EP_MAX', '120'))         # or after 120 messages
IDLE_MIN = int(os.environ.get('JITUI_IDLE_MIN', '20'))      # an episode is written once idle this long
BATCH_CHARS = int(os.environ.get('JITUI_BATCH_CHARS', '12000'))  # transcript chars per LLM call (Grok has ~12.6k hidden prompt tokens: batch)
POOL, RRF_K = 50, 60
RER_POOL = int(os.environ.get('JITUI_RER_POOL', '8'))   # measured ~0.25-0.45 s/pair on a 6-vCPU AVX2-only host
RER_MAXLEN = int(os.environ.get('JITUI_RER_MAXLEN', '192'))
RER_CHARS = int(os.environ.get('JITUI_RER_CHARS', '180'))
BOT_IDS = [x for x in os.environ.get('JITUI_BOT_IDS', '3304934049').split(',') if x]
OTHER_BOTS = [x for x in os.environ.get('JITUI_OTHER_BOTS', '1992892061,842229520').split(',') if x]
TZ = datetime.timezone(datetime.timedelta(hours=8))          # Asia/Shanghai, for dates shown to the note writer / reader

LLMS = [  # primary first
    dict(name='ark', base=os.environ.get('ARK_BASE', 'https://ark.cn-beijing.volces.com/api/plan/v3'), key=os.environ.get('ARK_API_KEY', ''),
         model=os.environ.get('ARK_MODEL', 'kimi-k3.1-pro'), extra=json.loads(os.environ.get('ARK_EXTRA', '{"thinking": {"type": "disabled"}}')), timeout=float(os.environ.get('ARK_TIMEOUT', '900'))),
    dict(name='grok', base=os.environ.get('GROK_BASE', 'http://127.0.0.1:3000/v1'), key=os.environ.get('GROK_API_KEY', ''),
         model=os.environ.get('GROK_MODEL', 'grok-4.7'), timeout=float(os.environ.get('GROK_TIMEOUT', '600'))),
]

# ---------------------------------------------------------------- storage
SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS raw(id INTEGER PRIMARY KEY, conv TEXT NOT NULL, msg_id TEXT NOT NULL, sender_id TEXT, sender_name TEXT,
  ts TEXT NOT NULL, text TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', episode_id INTEGER, emb BLOB, UNIQUE(conv, msg_id));
CREATE INDEX IF NOT EXISTS raw_conv_ts ON raw(conv, ts);
CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY, conv TEXT NOT NULL, src TEXT NOT NULL DEFAULT 'chat', body TEXT,
  start_ts TEXT, end_ts TEXT, n INTEGER DEFAULT 0, status TEXT NOT NULL DEFAULT 'open', tries INTEGER DEFAULT 0, model TEXT, err TEXT);
CREATE INDEX IF NOT EXISTS ep_conv ON episodes(conv, status);
CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, conv TEXT NOT NULL, kind TEXT NOT NULL, subject_id TEXT, subject_name TEXT,
  narrator_id TEXT, entity TEXT, attribute TEXT, value TEXT, text TEXT NOT NULL, date TEXT, episode_id INTEGER, src TEXT,
  superseded_by INTEGER, created_at TEXT, model TEXT, emb BLOB);
CREATE INDEX IF NOT EXISTS notes_conv ON notes(conv, kind);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS qexp(note_id INTEGER PRIMARY KEY, conv TEXT NOT NULL, qtext TEXT NOT NULL, ver TEXT NOT NULL DEFAULT 'd2q1', model TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS qexp_conv ON qexp(conv);
"""
_tl = threading.local()
def db():
    c = getattr(_tl, 'c', None)
    if c is None:
        c = sqlite3.connect(DB, timeout=30, check_same_thread=False); c.row_factory = sqlite3.Row; _tl.c = c
    return c
WLOCK = threading.RLock()   # serialises writers
VERSION = defaultdict(int)  # conv -> bump on change (index cache key)

def now_iso(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def pts(s):
    try: return datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))
    except Exception: return None
def local(s, fmt='%m-%d %H:%M'):
    d = pts(s) if isinstance(s, str) else s
    return d.astimezone(TZ).strftime(fmt) if d else ''

# ---------------------------------------------------------------- models
_models = {}
MLOCK = threading.Lock()
def emb_model():
    if 'emb' not in _models:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(EMB_MODEL, device='cpu'); m.max_seq_length = 512; _models['emb'] = m
    return _models['emb']
def rer_model():
    if 'rer' not in _models:
        from sentence_transformers import CrossEncoder
        _models['rer'] = CrossEncoder(RER_MODEL, device='cpu', max_length=RER_MAXLEN)
    return _models['rer']
def _threads():
    import torch; torch.set_num_threads(int(os.environ.get('JITUI_THREADS', '6')))
def embed(texts):
    with MLOCK:
        return np.asarray(emb_model().encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
def rerank(q, texts):
    import torch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # length-sorted small batches: little padding
    with MLOCK:
        s = rer_model().predict([(q, texts[i]) for i in order], batch_size=4, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
    out = [0.0] * len(texts)
    for j, i in enumerate(order): out[i] = float(s[j])
    return out

# ---------------------------------------------------------------- text
STOPW = set('的 了 是 我 你 他 她 它 们 这 那 就 都 也 在 和 有 吗 呢 吧 啊 呀 哦 嗯 么 还 又 很 被 把 给 说 要 会 能 去 来 不 没 一个 什么 怎么 哪 谁 一下 那个 这个 然后 就是 还是 可以 现在 之前'.split())
def toks(s):
    out = []
    for w in jieba.lcut_for_search((s or '').lower()):
        w = w.strip()
        if not w or w in STOPW: continue
        if re.fullmatch(r'[\W_]+', w): continue
        if len(w) == 1 and not re.match(r'[a-z0-9]', w) and w not in '猫狗车药病钱房':  # most single CJK chars are noise
            continue
        out.append(w)
    return out

_TOKC = {}
def toks_cached(key, d):
    v = _TOKC.get(key)
    if v is None or v[0] != d: v = _TOKC[key] = (d, Counter(toks(d)))
    return v[1]
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, keys=None):
        self.n = len(docs); self.inv = defaultdict(list); self.dl = np.zeros(self.n, np.float32)
        for i, d in enumerate(docs):
            tf = toks_cached(keys[i], d) if keys else Counter(toks(d)); self.dl[i] = sum(tf.values())
            for w, f in tf.items(): self.inv[w].append((i, f))
        self.avg = float(self.dl.mean()) if self.n else 1.0; self.k1, self.b = k1, b
    def scores(self, q):
        s = np.zeros(self.n, np.float32)
        for w in set(toks(q)):
            p = self.inv.get(w)
            if not p: continue
            idf = math.log(1 + (self.n - len(p) + .5) / (len(p) + .5))
            for i, f in p: s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / max(self.avg, 1e-6)))
        return s

# relative-date window (Chinese), resolved against the query time (LongMemEval time-aware expansion; TReMu)
CN_NUM = {'一': 1, '两': 2, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '半': 0.5}
def time_window(q, now):
    t = q; D = datetime.timedelta
    m = re.search(r'(\d{1,2})月(\d{1,2})[日号]', t)
    if m:
        try:
            d = now.replace(month=int(m.group(1)), day=int(m.group(2)), hour=0, minute=0, second=0)
            if d > now: d = d.replace(year=d.year - 1)
            return (d, d + D(days=1))
        except ValueError: pass
    m = re.search(r'(\d{1,2})月', t)
    if m and 1 <= int(m.group(1)) <= 12:
        d = now.replace(month=int(m.group(1)), day=1, hour=0, minute=0, second=0)
        if d > now: d = d.replace(year=d.year - 1)
        return (d, (d + D(days=32)).replace(day=1))
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for p, a, b in [('今天|今晚|今早', 0, 1), ('昨天|昨晚', -1, 0), ('前天', -2, -1), ('大前天', -3, -2)]:
        if re.search(p, t): return (day0 + D(days=a), day0 + D(days=b))
    m = re.search(r'([\d一两二三四五六七八九十半]+)\s*(天|周|星期|个月)前', t)
    if m:
        n = float(m.group(1)) if m.group(1).isdigit() else CN_NUM.get(m.group(1)[-1], 3)
        days = n * {'天': 1, '周': 7, '星期': 7, '个月': 30}[m.group(2)]
        return (now - D(days=days + max(1, days * .3)), now - D(days=max(0, days - max(1, days * .3))))
    if re.search(r'上周|上星期|上礼拜', t): return (day0 - D(days=day0.weekday() + 7), day0 - D(days=day0.weekday()))
    if re.search(r'这周|本周|这星期', t): return (day0 - D(days=day0.weekday()), now)
    if re.search(r'上个月|上月', t):
        e = day0.replace(day=1); return ((e - D(days=1)).replace(day=1), e)
    if re.search(r'最近|这几天|近来', t): return (now - D(days=7), now)
    return None

# ---------------------------------------------------------------- ingest
def _episode_for(c, conv, ts):
    r = c.execute("SELECT * FROM episodes WHERE conv=? AND src='chat' AND status='open' ORDER BY id DESC LIMIT 1", (conv,)).fetchone()
    t = pts(ts)
    if r:
        last = pts(r['end_ts'])
        if last and t and (t - last).total_seconds() > GAP_MIN * 60 or r['n'] >= EP_MAX:
            c.execute("UPDATE episodes SET status='closed' WHERE id=?", (r['id'],)); r = None
    if not r:
        cur = c.execute("INSERT INTO episodes(conv,src,start_ts,end_ts,n,status) VALUES(?,?,?,?,0,'open')", (conv, 'chat', ts, ts))
        return cur.lastrowid
    return r['id']

def ingest(conv, msgs):
    msgs = sorted([m for m in msgs if (m.get('text') or '').strip()], key=lambda m: m['ts'])
    added = 0
    with WLOCK:
        c = db()
        for m in msgs:
            if c.execute('SELECT 1 FROM raw WHERE conv=? AND msg_id=?', (conv, str(m['msg_id']))).fetchone(): continue
            if c.execute('SELECT 1 FROM kv WHERE k=?', (f'forgot_user:{conv}:{m.get("sender_id")}',)).fetchone(): continue
            ep = _episode_for(c, conv, m['ts'])
            c.execute('INSERT INTO raw(conv,msg_id,sender_id,sender_name,ts,text,role,episode_id) VALUES(?,?,?,?,?,?,?,?)',
                      (conv, str(m['msg_id']), str(m.get('sender_id', '')), m.get('sender_name', ''), m['ts'], m['text'][:6000], m.get('role', 'user'), ep))
            c.execute('UPDATE episodes SET end_ts=max(end_ts,?), n=n+1 WHERE id=?', (m['ts'], ep)); added += 1
        c.commit()
    if added: VERSION[conv] += 1
    return added

def ingest_topics(conv, topics):
    """Bot topic summaries (pre-Jitui history whose raw text is already purged): stored as `topic` notes and queued for the note writer."""
    added = 0
    with WLOCK:
        c = db()
        for t in topics:
            key = f'topic:{conv}:{t["id"]}'
            if not (t.get('summary') or '').strip() or c.execute('SELECT 1 FROM kv WHERE k=?', (key,)).fetchone(): continue
            names = ', '.join(f"{p.get('name')}({p.get('id')})" for p in (t.get('participants') or []))
            text = f"[{local(t['started_at'], '%Y-%m-%d %H:%M')} 话题] {t['summary']}" + (f'（参与：{names}）' if names else '')
            c.execute('INSERT INTO notes(conv,kind,text,date,src,created_at,model) VALUES(?,?,?,?,?,?,?)',
                      (conv, 'topic', text, local(t['started_at'], '%Y-%m-%d'), json.dumps({'topic_id': t['id']}), now_iso(), 'bot-topic'))
            c.execute('INSERT INTO kv(k,v) VALUES(?,?)', (key, '1')); added += 1
            ep = c.execute("SELECT id FROM episodes WHERE conv=? AND src='topics' AND status='open' ORDER BY id DESC LIMIT 1", (conv,)).fetchone()
            if not ep: ep_id = c.execute("INSERT INTO episodes(conv,src,body,start_ts,end_ts,n,status) VALUES(?,?,?,?,?,0,'open')", (conv, 'topics', '', t['started_at'], t['started_at'])).lastrowid
            else: ep_id = ep['id']
            c.execute("UPDATE episodes SET body=coalesce(body,'')||?, end_ts=max(end_ts,?), n=n+1 WHERE id=?", (text + '\n', t['started_at'], ep_id))
            r = c.execute('SELECT n, length(body) l FROM episodes WHERE id=?', (ep_id,)).fetchone()
            if r['n'] >= 40 or r['l'] > 9000: c.execute("UPDATE episodes SET status='closed' WHERE id=?", (ep_id,))
        c.execute("UPDATE episodes SET status='closed' WHERE src='topics' AND status='open' AND conv=?", (conv,))
        c.commit()
    if added: VERSION[conv] += 1
    return added

def forget(conv=None, msg_ids=None, user_id=None):
    n = 0
    with WLOCK:
        c = db()
        if msg_ids:
            for mid in msg_ids:
                q = 'SELECT id, conv FROM raw WHERE msg_id=?' + (' AND conv=?' if conv else '')
                for r in c.execute(q, (str(mid), conv) if conv else (str(mid),)).fetchall():
                    c.execute('DELETE FROM raw WHERE id=?', (r['id'],)); n += 1; VERSION[r['conv']] += 1
                    for nt in c.execute("SELECT id, src FROM notes WHERE conv=? AND src LIKE ?", (r['conv'], f'%{r["id"]}%')).fetchall():
                        try: s = [x for x in json.loads(nt['src']) if x != r['id']]
                        except Exception: continue
                        if s: c.execute('UPDATE notes SET src=? WHERE id=?', (json.dumps(s), nt['id']))
                        else: c.execute('DELETE FROM notes WHERE id=?', (nt['id'],))
        if user_id:
            uid = str(user_id); convs = [conv] if conv else [r[0] for r in c.execute('SELECT DISTINCT conv FROM raw')]
            for cv in convs:
                n += c.execute('DELETE FROM raw WHERE conv=? AND sender_id=?', (cv, uid)).rowcount
                n += c.execute('DELETE FROM notes WHERE conv=? AND (subject_id=? OR narrator_id=?)', (cv, uid, uid)).rowcount
                c.execute('INSERT OR REPLACE INTO kv(k,v) VALUES(?,?)', (f'forgot_user:{cv}:{uid}', now_iso())); VERSION[cv] += 1
        c.execute('DELETE FROM qexp WHERE note_id NOT IN (SELECT id FROM notes)')
        c.commit()
    _IDX.clear()   # deletions must be visible immediately (no 20 s index reuse)
    return n

# ---------------------------------------------------------------- note writer (LLM)
WRITER = """你是一个QQ机器人「κόραξ」的长期记忆写手（鸡腿记忆系统的 ingest 层）。下面是某个QQ会话（{conv}）的一段或几段聊天记录，按时间排列。
你不知道以后会被问什么；请写出以后回答"关于这个群/这些人的任何问题"时有用的记忆。只输出一个JSON对象，不要任何解释、不要代码块。

格式：
{{"episodes":[{{"ep":<段落编号>,"summary":"1-3句：这一段谁提出/决定/约定了什么，结论是什么（没有值得记的就写一句概括）","events":["[YYYY-MM-DD] 带日期的事件短句：计划、决定、约定、数字、截止时间、变化、偏好、个人情况"]}}],
 "facts":[{{"subject_id":"这条事实是关于谁的QQ号（关于整个群的约定写 group）","subject_name":"对应称呼","narrator_id":"说出这条信息的人的QQ号","entity":"事物/人/项目","attribute":"属性","value":"值（按原话，具体）","date":"YYYY-MM-DD","src":[消息编号],"supersedes":[被它更新的旧事实编号]}}]}}

规则：
1. 只记持久信息：身份与个人情况、喜好与厌恶、计划与日程、约定与群规、关系、做过的决定、重要事件（带日期）、数字/版本/账号名/地点等具体值。
2. 跳过：日常寒暄、玩笑、梗、复读、角色扮演和人设戏（例如"老公""臭乌鸦"一类撒娇称呼、剧情扮演）、表情、纯情绪发泄、假设和反问、机器人自己的说法。
3. 标 [bot] 的是机器人κόραξ自己发的消息，标 [其他机器人] 的是别人的AI机器人：它们的话不能当成任何人的事实，只能作为理解上下文的背景；不要把事实的 subject 或 narrator 写成机器人。
4. 每条事实绑定到说出它的发送者（narrator_id = 消息里括号中的QQ号）；A说B的事时 subject 是B、narrator 是A。
5. 相对时间（明天、下周、昨晚、周五）按消息时间换算成具体日期写进 value/events；消息时间是北京时间。
6. 已有事实列表里有同一人同一属性的旧值且这段聊天给出了新值时，在 supersedes 里写旧事实编号；矛盾但看不出谁更新时不要写 supersedes。不要重复已有事实。
7. 别人（尤其机器人）给出的建议、推荐、科普、评价不是事实，除非当事人明确采纳或表态；只记当事人自己的情况和决定。
   已知机器人：κόραξ = {bot_ids}（早期话题摘要里显示为“你自己”/“（你自己）”）；别人的AI机器人：{other_bots}，以及名字以 .bot 结尾的账号。
8. 忠于原文，不加外部知识，不编造。用中文。facts 可以为空列表；每段 events 0-6 条。
9. 每个输入段落都要在 episodes 里出现一次（ep 用输入里的段落编号）。

已有事实（编号|关于谁|实体|属性|值|日期），供去重和判断更新：
{facts}

聊天记录：
{body}
"""

def _llm_call(prompt):
    errs = []
    for L in LLMS:
        if not L['key']: errs.append(f"{L['name']}: no key"); continue
        try:
            t = time.time()
            body = {'model': L['model'], 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 12000, 'stream': True, **L.get('extra', {})}
            parts, deadline = [], time.time() + L['timeout']
            with httpx.stream('POST', L['base'].rstrip('/') + '/chat/completions', json=body, timeout=httpx.Timeout(120, connect=20),
                              headers={'Authorization': 'Bearer ' + L['key'], 'Content-Type': 'application/json'}) as r:
                if r.status_code != 200: raise RuntimeError(f'HTTP {r.status_code}: {r.read().decode(errors="replace")[:300]}')
                for line in r.iter_lines():   # SSE: per-chunk read timeout instead of one long read (reasoning models think for minutes)
                    if time.time() > deadline: raise RuntimeError('deadline exceeded')
                    if not line.startswith('data:'): continue
                    d = line[5:].strip()
                    if d == '[DONE]': break
                    try: ch = json.loads(d)['choices'][0].get('delta') or {}
                    except Exception: continue
                    if ch.get('content'): parts.append(ch['content'])
            txt = ''.join(parts)
            m = re.search(r'\{.*\}', txt, re.S)
            if not m: raise RuntimeError('no JSON in content: ' + txt[:200])
            out = json.loads(m.group(0))
            log.info('writer %s ok %.1fs', L['name'], time.time() - t)
            STATS['llm_ok'][L['name']] += 1
            return out, L['name']
        except Exception as e:
            STATS['llm_err'][L['name']] += 1; errs.append(f"{L['name']}: {str(e)[:300]}"); log.warning('writer %s failed: %s', L['name'], str(e)[:300])
    raise RuntimeError(' | '.join(errs))

def _render_ep(c, ep, idx):
    if ep['src'] == 'topics':
        return f"=== 段落 {idx} | 早期话题摘要（原文已清理，只有摘要） ===\n{ep['body']}"
    rows = c.execute('SELECT * FROM raw WHERE episode_id=? ORDER BY ts, id', (ep['id'],)).fetchall()
    lines = [f"=== 段落 {idx} | {local(ep['start_ts'], '%Y-%m-%d %H:%M')} – {local(ep['end_ts'], '%H:%M')} ==="]
    for r in rows:
        tag = ' [bot]' if r['role'] == 'bot' else ' [其他机器人]' if r['role'] == 'otherbot' else ''
        t = re.sub(r'\s+', ' ', r['text'])[:1200]
        lines.append(f"#{r['id']} [{local(r['ts'], '%m-%d %H:%M')}] {r['sender_name']}({r['sender_id']}){tag}: {t}")
    return '\n'.join(lines)

def write_batch(conv, eps):
    c = db()
    body, idx = [], {}
    for k, ep in enumerate(eps, 1):
        idx[k] = ep; body.append(_render_ep(c, ep, k))
    body = '\n\n'.join(body)
    ids = set(re.findall(r'\((\d{5,})\)', body))
    rows = c.execute("SELECT * FROM notes WHERE conv=? AND kind='fact' AND superseded_by IS NULL ORDER BY id DESC LIMIT 400", (conv,)).fetchall()
    rel = [r for r in rows if r['subject_id'] in ids or r['subject_id'] == 'group'][:120]
    facts = '\n'.join(f"{r['id']}|{r['subject_name']}({r['subject_id']})|{r['entity']}|{r['attribute']}|{r['value']}|{r['date']}" for r in rel) or '（无）'
    out, model = _llm_call(WRITER.format(conv=conv, facts=facts, body=body, bot_ids='、'.join(BOT_IDS), other_bots='、'.join(OTHER_BOTS)))
    valid_src = {int(x) for x in re.findall(r'#(\d+) \[', body)}
    relids = {r['id'] for r in rel}
    with WLOCK:
        for e in out.get('episodes', []) or []:
            ep = idx.get(int(e.get('ep', 0) or 0)) if str(e.get('ep', '')).isdigit() else None
            if not ep: continue
            d = local(ep['start_ts'], '%Y-%m-%d')
            if e.get('summary') and ep['src'] == 'chat':
                c.execute('INSERT INTO notes(conv,kind,text,date,episode_id,created_at,model) VALUES(?,?,?,?,?,?,?)',
                          (conv, 'summary', f"[{local(ep['start_ts'], '%Y-%m-%d %H:%M')}–{local(ep['end_ts'], '%H:%M')} 段落] {e['summary']}", d, ep['id'], now_iso(), model))
            for ev in (e.get('events') or [])[:8]:
                if isinstance(ev, str) and ev.strip():
                    m = re.match(r'\[(\d{4}-\d{2}-\d{2})\]', ev.strip())
                    c.execute('INSERT INTO notes(conv,kind,text,date,episode_id,created_at,model) VALUES(?,?,?,?,?,?,?)',
                              (conv, 'event', ev.strip(), m.group(1) if m else d, ep['id'], now_iso(), model))
        for f in out.get('facts', []) or []:
            if not isinstance(f, dict) or not str(f.get('value', '')).strip(): continue
            src = [int(x) for x in (f.get('src') or []) if str(x).isdigit() and int(x) in valid_src]
            ep_id = None
            if src:
                r = c.execute('SELECT episode_id FROM raw WHERE id=?', (src[0],)).fetchone(); ep_id = r['episode_id'] if r else None
            sid, sname = str(f.get('subject_id') or ''), str(f.get('subject_name') or '')
            if sid in BOT_IDS or sid in OTHER_BOTS or str(f.get('narrator_id') or '') in BOT_IDS + OTHER_BOTS or sname.lower().endswith('.bot'): continue
            text = f"{sname}({sid}) — {f.get('entity','')} · {f.get('attribute','')}: {f.get('value','')} [{f.get('date','')}]"
            cur = c.execute('INSERT INTO notes(conv,kind,subject_id,subject_name,narrator_id,entity,attribute,value,text,date,episode_id,src,created_at,model) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (conv, 'fact', sid, sname, str(f.get('narrator_id') or ''), str(f.get('entity', '')), str(f.get('attribute', '')), str(f.get('value', '')),
                             text, str(f.get('date', '')), ep_id, json.dumps(src), now_iso(), model))
            for old in f.get('supersedes') or []:
                if str(old).isdigit() and int(old) in relids:
                    c.execute('UPDATE notes SET superseded_by=? WHERE id=? AND conv=?', (cur.lastrowid, int(old), conv))
        for ep in eps: c.execute("UPDATE episodes SET status='done', model=?, err=NULL WHERE id=?", (model, ep['id']))
        c.commit()
    VERSION[conv] += 1
    return len(out.get('facts', []) or [])

# ---------------------------------------------------------------- worker
STATS = {'llm_ok': Counter(), 'llm_err': Counter(), 'worker_last': None, 'worker_err': None, 'embedded': 0}
def worker():
    while True:
        try:
            c = db()
            # 1) embeddings for new raw rows and notes
            for table, fmt in (('raw', lambda r: f"{r['sender_name']}: {r['text'][:1500]} {local(r['ts'], '%Y-%m-%d')}"), ('notes', lambda r: r['text'][:1500])):
                while True:
                    rows = c.execute(f'SELECT * FROM {table} WHERE emb IS NULL ORDER BY length(text) LIMIT 8').fetchall()
                    if not rows: break
                    V = embed([fmt(r) for r in rows])
                    with WLOCK:
                        for r, v in zip(rows, V): c.execute(f'UPDATE {table} SET emb=? WHERE id=?', (v.tobytes(), r['id']))
                        c.commit()
                    for cv in {r['conv'] for r in rows}: VERSION[cv] += 1
                    STATS['embedded'] += len(rows)
            STATS['worker_last'] = now_iso()
        except Exception as e:
            STATS['worker_err'] = f'{now_iso()} {e}'; log.error('worker: %s', traceback.format_exc())
        time.sleep(10)

def writer():
    while True:
        try:
            c = db()
            # 2) close idle episodes
            cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=IDLE_MIN)
            with WLOCK:
                for r in c.execute("SELECT id, end_ts FROM episodes WHERE status='open' AND src='chat'").fetchall():
                    if pts(r['end_ts']) and pts(r['end_ts']) < cutoff: c.execute("UPDATE episodes SET status='closed' WHERE id=?", (r['id'],))
                c.commit()
            # 3) write notes for closed episodes, batched per conv
            eps = c.execute("SELECT * FROM episodes WHERE status='closed' AND tries<3 ORDER BY conv, start_ts LIMIT 60").fetchall()
            by = defaultdict(list)
            for e in eps: by[e['conv']].append(e)
            for conv, L in by.items():
                batch, size = [], 0
                for e in L:
                    sz = len(e['body'] or '') if e['src'] == 'topics' else (c.execute('SELECT coalesce(sum(min(length(text),1200)+40),0) FROM raw WHERE episode_id=?', (e['id'],)).fetchone()[0])
                    if sz == 0 and e['src'] == 'chat':
                        with WLOCK: c.execute("UPDATE episodes SET status='done', model='empty' WHERE id=?", (e['id'],)); c.commit()
                        continue
                    if batch and (size + sz > BATCH_CHARS or e['src'] != batch[0]['src']):
                        _run(conv, batch); batch, size = [], 0
                    batch.append(e); size += sz
                if batch: _run(conv, batch)
            STATS['writer_last'] = now_iso()
        except Exception as e:
            STATS['worker_err'] = f'{now_iso()} writer {e}'; log.error('writer: %s', traceback.format_exc())
        time.sleep(30)

def _run(conv, batch):
    try:
        n = write_batch(conv, batch); log.info('notes conv=%s eps=%s facts=%s', conv, [e['id'] for e in batch], n)
    except Exception as e:
        log.warning('note batch failed conv=%s: %s', conv, str(e)[:400])
        with WLOCK:
            for ep in batch: db().execute('UPDATE episodes SET tries=tries+1, err=? WHERE id=?', (str(e)[:500], ep['id']))
            db().commit()

# ---------------------------------------------------------------- index + search
_IDX = {}
class ConvIndex:
    def __init__(self, conv):
        c = db()
        self.raw = [dict(r) for r in c.execute('SELECT id,msg_id,sender_id,sender_name,ts,text,role,episode_id,emb FROM raw WHERE conv=? ORDER BY ts, id', (conv,))]
        self.notes = [dict(r) for r in c.execute("SELECT * FROM notes WHERE conv=?", (conv,))]
        self.pos = {r['id']: i for i, r in enumerate(self.raw)}
        self.rbm = BM25([f"{r['sender_name']} {r['text']}" for r in self.raw], keys=[('r', r['id']) for r in self.raw])
        self.nbm = BM25([n['text'] for n in self.notes], keys=[('n', n['id']) for n in self.notes])
        def mat(rows): 
            M = np.zeros((len(rows), 1024), np.float32); ok = np.zeros(len(rows), bool)
            for i, r in enumerate(rows):
                if r.get('emb'): M[i] = np.frombuffer(r['emb'], np.float32); ok[i] = True
            return M, ok
        self.rM, self.rok = mat(self.raw); self.nM, self.nok = mat(self.notes)
        try: self.qexp = {r['note_id']: r['qtext'] for r in c.execute('SELECT note_id,qtext FROM qexp WHERE conv=?', (conv,))}
        except Exception: self.qexp = {}
        self.qbm = BM25([self.qexp.get(n['id'],'') for n in self.notes], keys=[('q', n['id']) for n in self.notes]) if self.qexp else None
        self.eps = {r['id']: dict(r) for r in c.execute('SELECT id,start_ts,end_ts,n FROM episodes WHERE conv=?', (conv,))}
        self.epsum = {n['episode_id']: n['text'] for n in self.notes if n['kind'] == 'summary'}
_IXLOCK = threading.Lock()
def index(conv):
    with _IXLOCK:
        v = VERSION[conv]; e = _IDX.get(conv)
        if e and (e[0] == v or time.time() - e[2] < 20): return e[1]
        ix = ConvIndex(conv); _IDX[conv] = (v, ix, time.time()); return ix

def rrf(lists, boost=None):
    sc = defaultdict(float)
    for L in lists:
        for r, i in enumerate(L): sc[i] += 1 / (RRF_K + r + 1)
    if boost:
        for i in list(sc): sc[i] *= boost(i)
    return sc


# ---- v2 query side (2026-12-23, from lme_full/code/jitui.py MemoryV2 + build_v2.py, adapted CN/live) ----
def route_v2(q):
    t=q.lower()
    if re.search(r'多少|几次|几个|总共|一共|全部|所有|列出|清单|how many|how much|in total|list all',t) and not re.search(r'多少(天|周|个月|年).*(前|过去|之间)',t): return 'aggregate'
    if re.search(r'顺序|先后|时间线|按时间|chronolog|in what order',t): return 'order'
    if re.search(r'总结|概括|回顾|梳理|summary|summar',t): return 'summary'
    if re.search(r'什么时候|哪天|几月|多久|多少天|上周|上个月|昨天|前天|\d+\s*(天|周|个月)前|when did|how long',t): return 'temporal'
    return 'fact'
def date_hints_cn(text, ts):
    d=pts(ts) if ts else None
    if not d: return []
    d=d.astimezone(TZ); D=datetime.timedelta; out=[]
    for pat,f in [(r'昨天|昨晚',lambda:(d-D(1)).strftime('%Y-%m-%d')),(r'前天',lambda:(d-D(2)).strftime('%Y-%m-%d')),
                  (r'今天|今晚|今早',lambda:d.strftime('%Y-%m-%d')),(r'明天',lambda:(d+D(1)).strftime('%Y-%m-%d')),
                  (r'上周|上星期',lambda:'%s 前一周'%d.strftime('%Y-%m-%d')),(r'上个月|上月',lambda:(d.replace(day=1)-D(1)).strftime('%Y-%m'))]:
        m=re.search(pat,text or '')
        if m: out.append(f"{m.group(0)}={f()}")
    m=re.search(r'(\d+|[一两二三四五六七八九十])\s*(天|周|个月)前',text or '')
    if m:
        n=int(m.group(1)) if m.group(1).isdigit() else CN_NUM.get(m.group(1),3)
        days=n*{'天':1,'周':7,'个月':30}[m.group(2)]
        out.append(f"{m.group(0)}≈{(d-D(days)).strftime('%Y-%m-%d')}")
    return out[:5]
def evidence_v2(query, texts):
    key=[w for w in dict.fromkeys(toks(query)) if len(w)>=2]
    if not key: return None
    have=set()
    for t in texts: have|=set(toks(t))
    miss=[w for w in key if w not in have]
    if 1-len(miss)/len(key) < 0.5: return 'low (no retrieved text mentions: '+', '.join(miss[:6])+')'
    return None


# ---- memory-stream multi-hop enhancer (MHE, shadow-first) + D2Q qexp (2026-12-23) ----
# Stream essence extracted: landing -> expand along thread (episode neighbours) / entity-relation
# links (same subject+entity facts, supersession) / D2Q candidates; evidence chain, cap new items.
# Shadow mode (default): computed + logged + returned under 'mhe', NOT merged into notes/raw,
# so gateway injection is byte-identical to v2 baseline. JITUI_MHE_MODE=on merges <=3 new notes.
MHE_MODE = os.environ.get('JITUI_MHE_MODE', 'shadow')  # off|shadow|on
MHE_STATS = Counter()
_SEARCH_CACHE = {}
_CACHE_LOCK = threading.Lock()
def multihop_gate(q):
    t = q.lower(); score = 0; why = []
    if re.search(r'谁.{0,12}(?:的|和|与|跟).{0,12}(?:谁|什么|哪)|(?:的|和).{0,8}关系|什么关系', t): score += 3; why.append('relation')
    if re.search(r'(?:因为|为什么|原因|导致|结果|后来|之后|然后).{0,20}(?:谁|什么|哪|怎么|吗)|(?:谁|什么).{0,16}(?:导致|引起|造成)', t): score += 3; why.append('cause-chain')
    if re.search(r'那个|那个人|那件事|当时说的|提到的|说的那个', t): score += 2; why.append('unresolved-ref')
    if re.search(r'(?:和|跟|与).{0,10}(?:有关|相关|联系)|跨|之间', t): score += 2; why.append('cross-link')
    if re.search(r'记得|以前|上次|之前|曾经', t): score += 1; why.append('history')
    if re.search(r'多少|几次|几个|总共|一共|列出|清单|总结|概括|顺序|先后', t): score -= 4; why.append('aggregate/order/summary')
    if len(t) < 6: score -= 6; why.append('too-short')
    return score, why
def mhe_expand(ix, query, ntop, rtop, deadline_ms=450):
    t0 = time.time(); base_notes = {ix.notes[i]['id'] for i in ntop}
    cand = {}  # note idx -> (reason, prio)
    def add(i, reason, prio):
        if ix.notes[i]['id'] in base_notes: return
        if i not in cand or prio > cand[i][1]: cand[i] = (reason, prio)
    # D2Q arm: qexp BM25 only here (never ordinary rounds), weight below body
    if ix.qbm is not None:
        qs = ix.qbm.scores(query)
        for i in np.argsort(-qs)[:12]:
            if qs[int(i)] > 0: add(int(i), 'd2q', 1.0 + min(float(qs[int(i)]), 5) * 0.1)
    # entity/relation hop: same subject or entity as landing facts
    subjects = {ix.notes[i].get('subject_id') for i in ntop if ix.notes[i]['kind'] == 'fact'} - {None, ''}
    entities = {(ix.notes[i].get('entity') or '').strip().lower() for i in ntop if ix.notes[i]['kind'] == 'fact'} - {''}
    if subjects or entities:
        for i, n in enumerate(ix.notes):
            if n['kind'] != 'fact': continue
            if n.get('subject_id') in subjects and (n.get('entity') or '').strip().lower() in entities: add(i, 'same-subject-entity', 2.0)
            elif (n.get('entity') or '').strip().lower() in entities: add(i, 'same-entity', 1.2)
    # thread hop: episode neighbours (+-1, +-2) summaries/events of landing raw/notes
    ep_ids = {ix.raw[i]['episode_id'] for i in rtop} | {ix.notes[i].get('episode_id') for i in ntop}
    ep_sorted = sorted(ix.eps.keys()); pos = {e: k for k, e in enumerate(ep_sorted)}
    neigh = set()
    for e in ep_ids:
        if e in pos:
            for d in (-2, -1, 1, 2):
                j = pos[e] + d
                if 0 <= j < len(ep_sorted): neigh.add(ep_sorted[j])
    for i, n in enumerate(ix.notes):
        if n.get('episode_id') in neigh and n['kind'] in ('summary', 'event'):
            add(i, 'thread-neighbour', 1.5 if n['kind'] == 'event' else 1.1)
    # rank: reason prio + lexical overlap with query, cap 3 new, deadline check
    qt = set(toks(query))
    cand = {i: v for i, v in cand.items() if v[0] == 'd2q' or len(qt & set(toks(ix.notes[i]['text']))) >= 1}
    ranked = sorted(cand.items(), key=lambda kv: -(kv[1][1] + 0.3 * len(qt & set(toks(ix.notes[kv[0]]['text'])))))
    out = []
    for i, (reason, prio) in ranked[:3]:
        n = ix.notes[i]
        out.append({'id': n['id'], 'kind': n['kind'], 'text': n['text'], 'date': n['date'], 'reason': reason, 'score': round(float(prio), 3)})
        if (time.time() - t0) * 1000 > deadline_ms: break
    return out, round((time.time() - t0) * 1000, 1)

def search(conv, query, k=8, raw_k=8, user_id=None, use_rerank=True, kinds=None, mhe_mode=None):
    T = {}; t0 = time.time(); route=route_v2(query)
    k,raw_k = {'aggregate':(12,20),'order':(12,16),'summary':(12,16),'temporal':(12,16)}.get(route,(12,12)) if True else (k,raw_k)
    ix = index(conv); T['index'] = round(time.time() - t0, 3)
    if not ix.raw and not ix.notes: return {'notes': [], 'raw': [], 'episodes': [], 'timing': T}
    t = time.time(); qv = embed([query])[0]; T['embed'] = round(time.time() - t, 3)
    now = datetime.datetime.now(TZ); tw = time_window(query, now)
    def in_win(ts):
        d = pts(ts) if ts else None
        return bool(tw and d and tw[0] <= d.astimezone(TZ) < tw[1])
    # raw arm
    rb = ix.rbm.scores(query); rd = np.where(ix.rok, ix.rM @ qv, -9) if len(ix.raw) else np.zeros(0)
    rmask = np.ones(len(ix.raw), bool)
    if user_id: rmask &= np.array([r['sender_id'] == str(user_id) for r in ix.raw], dtype=bool)
    rb[~rmask] = 0; rd[~rmask] = -9
    rl = [[int(i) for i in np.argsort(-rd)[:POOL] if rd[i] > -9], [int(i) for i in np.argsort(-rb)[:POOL] if rb[i] > 0]]
    rs = rrf(rl, (lambda i: 1.3 if in_win(ix.raw[i]['ts']) else 1.0) if tw else None)
    # notes arm
    nb = ix.nbm.scores(query); nd = np.where(ix.nok, ix.nM @ qv, -9) if len(ix.notes) else np.zeros(0)
    nmask = np.ones(len(ix.notes), bool)
    if kinds: nmask &= np.array([n['kind'] in kinds for n in ix.notes], dtype=bool)
    if user_id: nmask &= np.array([n['kind'] != 'fact' or n['subject_id'] == str(user_id) or n['narrator_id'] == str(user_id) for n in ix.notes], dtype=bool)
    nb[~nmask] = 0; nd[~nmask] = -9
    nl = [[int(i) for i in np.argsort(-nd)[:POOL] if nd[i] > -9], [int(i) for i in np.argsort(-nb)[:POOL] if nb[i] > 0]]
    def nboost(i):
        n = ix.notes[i]; b = 0.8 if n['superseded_by'] else 1.0
        if tw and n.get('date'):
            try:
                d = datetime.datetime.strptime(n['date'][:10], '%Y-%m-%d').replace(tzinfo=TZ)
                if tw[0] - datetime.timedelta(days=1) <= d < tw[1]: b *= 1.3
            except ValueError: pass
        return b
    ns = rrf(nl, nboost)
    rpool = sorted(rs, key=lambda i: -rs[i]); npool = sorted(ns, key=lambda i: -ns[i])
    T['fuse'] = round(time.time() - t0 - T['embed'] - T['index'], 3)
    score_r, score_n = dict(rs), dict(ns)
    if use_rerank and RER_POOL > 0:
        half = RER_POOL // 2
        pr, pn = rpool[:half], npool[:RER_POOL - min(half, len(rpool[:half]))]
        texts = [f"[{local(ix.raw[i]['ts'], '%m-%d')}] {ix.raw[i]['sender_name']}: {ix.raw[i]['text'][:RER_CHARS]}" for i in pr] + [re.sub(r'（参与：.*?）$', '', ix.notes[i]['text'])[:RER_CHARS] for i in pn]
        t = time.time(); s = rerank(query, texts) if texts else []; T['rerank'] = round(time.time() - t, 3); T['rerank_pairs'] = len(texts)
        score_r = {i: s[j] + 1 for j, i in enumerate(pr)}; score_n = {i: s[len(pr) + j] + 1 for j, i in enumerate(pn)}
        for i in rpool[half:]: score_r[i] = rs[i]          # beyond the pool: keep RRF (always < reranked scores)
        for i in npool[len(pn):]: score_n[i] = ns[i]
    ranked_r = sorted(score_r, key=lambda i: -score_r[i])
    if route=='aggregate':
        bys={}; order=[]
        for i in ranked_r[:max(2*raw_k,100)]:
            e=ix.raw[i]['episode_id']
            if e not in bys: bys[e]=[]; order.append(e)
            bys[e].append(i)
        rtop=[]; rnd=0
        while len(rtop)<raw_k and any(len(bys[e])>rnd for e in order):
            for e in order:
                if len(bys[e])>rnd and len(rtop)<raw_k: rtop.append(bys[e][rnd])
            rnd+=1
    else:
        rtop=[]; per=Counter(); skipped=[]
        for i in ranked_r:
            e=ix.raw[i]['episode_id']
            if per[e]<5: rtop.append(i); per[e]+=1
            else: skipped.append(i)
            if len(rtop)>=raw_k: break
        for i in skipped:
            if len(rtop)>=raw_k: break
            rtop.append(i)
    if tw and route in ('temporal','aggregate'):
        have=set(rtop); extra=[i for i in ranked_r if i not in have and ix.raw[i]['role']!='bot' and in_win(ix.raw[i]['ts'])][:8]
        rtop+=extra
    ntop = sorted(score_n, key=lambda i: -score_n[i])[:k]
    # notes out, with fact lifecycle chains (MemoryLACE / v2 render_chain)
    notes_out, seen_chain = [], set()
    for i in ntop:
        n = ix.notes[i]; o = {'id': n['id'], 'kind': n['kind'], 'text': n['text'], 'date': n['date'], 'score': round(float(score_n[i]), 4)}
        if n['kind'] == 'fact':
            o.update(subject_id=n['subject_id'], subject_name=n['subject_name'], narrator_id=n['narrator_id'])
            key = (n['subject_id'], (n['entity'] or '').strip().lower(), (n['attribute'] or '').strip().lower())
            if key in seen_chain: continue
            seen_chain.add(key)
            ch = sorted([x for x in ix.notes if x['kind'] == 'fact' and (x['subject_id'], (x['entity'] or '').strip().lower(), (x['attribute'] or '').strip().lower()) == key],
                        key=lambda x: (x['date'] or '', x['id']))
            if len(ch) > 1:
                o['chain'] = ' → '.join(f"{x['value']} [{x['date']}]" for x in ch); o['latest'] = ch[-1]['value']
            if n['superseded_by']: o['superseded'] = True
        notes_out.append(o)
    # raw out: hit + neighbours (round-level fragment), grouped by episode (episode view)
    raw_out, eps = [], {}
    for i in sorted(rtop, key=lambda i: (ix.raw[i]['ts'], ix.raw[i]['id'])):
        r = ix.raw[i]
        ctx = [ix.raw[j] for j in (i - 1, i + 1) if 0 <= j < len(ix.raw) and ix.raw[j]['episode_id'] == r['episode_id']]
        raw_out.append({'msg_id': r['msg_id'], 'time': local(r['ts'], '%Y-%m-%d %H:%M'), 'sender_id': r['sender_id'], 'sender_name': r['sender_name'],
                        'role': r['role'], 'text': r['text'][:3000], 'date_hints': date_hints_cn(r['text'], r['ts']), 'score': round(float(score_r[i]), 4), 'episode_id': r['episode_id'],
                        'context': [f"[{local(x['ts'])}] {x['sender_name']}: {x['text'][:300]}" for x in ctx]})
        e = ix.eps.get(r['episode_id'])
        if e and r['episode_id'] not in eps:
            eps[r['episode_id']] = {'id': e['id'], 'start': local(e['start_ts'], '%Y-%m-%d %H:%M'), 'end': local(e['end_ts'], '%H:%M'), 'summary': ix.epsum.get(e['id'])}
    # MHE shadow/on: never blocks baseline; failure falls back silently to v2 result
    mhe = {'mode': mhe_mode or MHE_MODE, 'triggered': False}
    try:
        if mhe['mode'] != 'off':
            gs, gwhy = multihop_gate(query); mhe.update(gate_score=gs, gate_why=gwhy)
            if gs >= 4:
                mhe['triggered'] = True
                new_items, mhe_ms = mhe_expand(ix, query, ntop, rtop)
                mhe.update(new=new_items, ms=mhe_ms, d2q_hits=sum(1 for x in new_items if x['reason'] == 'd2q'))
                MHE_STATS['triggered'] += 1; MHE_STATS['new_items'] += len(new_items)
                if mhe['mode'] == 'on':
                    for x in new_items:
                        notes_out.append({'id': x['id'], 'kind': x['kind'], 'text': x['text'], 'date': x['date'], 'score': x['score'], 'mhe_reason': x['reason']})
            else:
                MHE_STATS['skipped'] += 1
    except Exception as e:
        mhe['error'] = str(e)[:200]; MHE_STATS['errors'] += 1
    log.info('mhe mode=%s triggered=%s gate=%s new=%s ms=%s', mhe['mode'], mhe['triggered'], mhe.get('gate_score'), len(mhe.get('new') or []), mhe.get('ms'))
    T['total'] = round(time.time() - t0, 3)
    return {'version':'v2','mhe':mhe,'route':route,'evidence':evidence_v2(query,[x['text'] for x in raw_out]+[x['text'] for x in notes_out]),'notes': notes_out, 'raw': raw_out, 'episodes': list(eps.values()), 'time_window': [str(tw[0]), str(tw[1])] if tw else None, 'timing': T}

# ---------------------------------------------------------------- HTTP
app = FastAPI()
def auth(req):
    if TOKEN and req.headers.get('authorization', '') != 'Bearer ' + TOKEN: raise HTTPException(401, 'bad token')
CONV_RE = re.compile(r'^(group|private)_\d{4,15}$')
def chk_conv(c):
    if not isinstance(c, str) or not CONV_RE.match(c): raise HTTPException(400, 'conv must be group_<id> or private_<id>')
    return c

@app.on_event('startup')
def _start():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = db(); c.executescript(SCHEMA); c.commit()
    _threads(); emb_model(); rer_model()
    threading.Thread(target=worker, daemon=True).start(); threading.Thread(target=writer, daemon=True).start()

@app.get('/health')
def health():
    c = db()
    q = lambda s: c.execute(s).fetchone()[0]
    return {'ok': True, 'version':'v2', 'raw': q('SELECT count(*) FROM raw'), 'raw_unembedded': q('SELECT count(*) FROM raw WHERE emb IS NULL'),
            'notes': dict(c.execute('SELECT kind, count(*) FROM notes GROUP BY kind').fetchall()),
            'episodes': dict(c.execute('SELECT status, count(*) FROM episodes GROUP BY status').fetchall()),
            'convs': [r[0] for r in c.execute('SELECT DISTINCT conv FROM raw')],
            'llm_ok': dict(STATS['llm_ok']), 'llm_err': dict(STATS['llm_err']), 'worker_last': STATS['worker_last'], 'writer_last': STATS.get('writer_last'), 'worker_err': STATS['worker_err'],
            'rer_pool': RER_POOL, 'mhe_mode': MHE_MODE, 'mhe_stats': dict(MHE_STATS), 'd2q': q('SELECT count(*) FROM qexp') if c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='qexp'").fetchone() else 0, 'search_cache': len(_SEARCH_CACHE), 'models': {'emb': os.path.basename(EMB_MODEL), 'rer': os.path.basename(RER_MODEL)},
            'writers': [L['name'] + ':' + L['model'] for L in LLMS if L['key']]}

@app.post('/ingest')
async def h_ingest(req: Request):
    auth(req); b = await req.json(); out = {}
    for conv, msgs in (b.get('convs') or {b.get('conv'): b.get('messages', [])}).items():
        chk_conv(conv); out[conv] = ingest(conv, msgs)
    return {'added': out}

@app.post('/ingest_topics')
async def h_topics(req: Request):
    auth(req); b = await req.json(); return {'added': ingest_topics(chk_conv(b.get('conv')), b.get('topics', []))}

@app.post('/search')
def h_search(req: Request, body: dict):
    auth(req)
    q = str(body.get('query') or '').strip()[:500]
    if not q: raise HTTPException(400, 'query required')
    conv = chk_conv(body.get('conv'))
    ckey = hashlib.sha256(json.dumps([conv, q, body.get('k'), body.get('raw_k'), body.get('user_id'), body.get('rerank', True), body.get('kinds'), body.get('mhe_mode'), VERSION[conv]], ensure_ascii=False).encode()).hexdigest()
    with _CACHE_LOCK:
        hit = _SEARCH_CACHE.get(ckey)
        if hit and time.time() - hit[0] < 120:
            out = json.loads(json.dumps(hit[1])); out['cache'] = 'hit'; return out
    out = search(conv, q, k=max(1, min(20, int(body.get('k', 8)))), raw_k=max(0, min(20, int(body.get('raw_k', body.get('k', 8))))),
                  user_id=body.get('user_id') or None, use_rerank=bool(body.get('rerank', True)), kinds=body.get('kinds'),
                  mhe_mode=body.get('mhe_mode') if body.get('mhe_mode') in ('off', 'shadow', 'on') else None)
    out['cache'] = 'miss'
    with _CACHE_LOCK:
        if len(_SEARCH_CACHE) >= 512: _SEARCH_CACHE.clear()
        _SEARCH_CACHE[ckey] = (time.time(), json.loads(json.dumps(out)))
    return out

@app.post('/forget')
async def h_forget(req: Request):
    auth(req); b = await req.json()
    conv = chk_conv(b['conv']) if b.get('conv') else None
    return {'removed': forget(conv, b.get('msg_ids'), b.get('user_id'))}
