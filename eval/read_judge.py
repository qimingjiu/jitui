"""Reader + judge (Volcano kimi-k3.1-pro, thinking enabled), resumable, concurrent.
  python read_judge.py read  [workers=12]  -> answers.jsonl  {qid, answer, finish, usage, model}
  python read_judge.py judge [workers=12]  -> judgments.jsonl {qid, label, raw, usage}
Judge prompt = official LongMemEval get_anscheck_prompt (official/evaluate_qa.py, verbatim, single user message, label = 'yes' in
response.lower() as in the official script; v3: strict parse_label, None -> retry/fail file). Reader never sees gold; judge reads gold.jsonl."""
import json, os, sys, glob, threading, time, importlib.util
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ark
from parse_label import parse_label
try:
    from cfg import CFG, LEGACY
except Exception: CFG, LEGACY = 'nocfg', ('legacy_v1', 'legacy_v2')
RUN_CFG = os.environ.get('LME_CFG', CFG)
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
MODEL = os.environ.get('LME_MODEL', 'kimi-k3.1-pro')
spec = importlib.util.spec_from_file_location('evaluate_qa_official', os.path.join(os.path.dirname(os.path.abspath(__file__)),'official','evaluate_qa_prompt.py'))
OFF = importlib.util.module_from_spec(spec); spec.loader.exec_module(OFF)
lk = threading.Lock()
SUF = os.environ.get('LME_SUF', '')   # '' = v1 files, '_v2' = views_v2/, answers_v2.jsonl, judgments_v2.jsonl
def done_ids(fn):
    # v3 §1.3: a row counts as done only if it carries this cfg (or a legacy tag) AND a real answer / a parsed label
    ok = set()
    if os.path.exists(fn):
        for l in open(fn):
            r = json.loads(l)
            if r.get('cfg') in (RUN_CFG,) + LEGACY and (r.get('answer') or r.get('label') is not None): ok.add(r['qid'])
    return ok
def run(kind, nw, limit=None):
    out = f'{W}/{"answers" if kind == "read" else "judgments"}{SUF}.jsonl'; have = done_ids(out)
    if kind == 'read':
        items = [json.load(open(f)) for f in sorted(glob.glob(f'{W}/views{SUF}/q*.json'))]
        bad = [x['qid'] for x in items if x.get('cfg', 'legacy_v2') not in (RUN_CFG,) + LEGACY]
        if bad and '--force' not in sys.argv: raise SystemExit(f'views with foreign cfg: {bad[:5]} (use --force)')
    else:
        A = {json.loads(l)['qid']: json.loads(l) for l in open(f'{W}/answers{SUF}.jsonl')}
        G = [json.loads(l) for l in open(f'{W}/gold.jsonl')]
        items = [g | {'answer_pred': A[g['qid']]['answer']} for g in G if g['qid'] in A]
    items = [x for x in items if x['qid'] not in have][:limit]
    print(kind, 'todo', len(items), 'have', len(have), flush=True); f = open(out, 'a'); t0 = time.time(); n = [0]
    def one(x):
        if kind == 'read':
            msgs = [{'role': 'system', 'content': x['system']}, {'role': 'user', 'content': x['user']}]
            for attempt in range(3):
                txt, fin, u, m = ark.chat(msgs, model=MODEL, max_tokens=65536, thinking=True)
                if txt: break
            rec = {'qid': x['qid'], 'answer': txt, 'finish': fin, 'usage': u, 'model': m, 'cfg': RUN_CFG}
        else:
            p = OFF.get_anscheck_prompt(x['type'], x['question'], x['answer'], x['answer_pred'], abstention=x['abstention'])
            for attempt in range(3):
                txt, fin, u, m = ark.chat([{'role': 'user', 'content': p}], model=MODEL, max_tokens=16384, thinking=True)
                if parse_label(txt) is not None: break
            rec = {'qid': x['qid'], 'label': parse_label(txt), 'raw': txt[:2000], 'finish': fin, 'usage': u, 'model': m, 'cfg': RUN_CFG}
        bad = (not rec.get('answer')) if kind == 'read' else rec.get('label') is None
        with lk:
            if bad: open(f'{W}/fail{SUF}.jsonl', 'a').write(json.dumps(rec, ensure_ascii=False) + '\n'); return   # §1.3: never write empty/unparsed rows
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); n[0] += 1
            if n[0] % 10 == 0: print(kind, n[0], f'{time.time()-t0:.0f}s', ark.STATS, flush=True)
    def safe(x):
        try: one(x)
        except Exception as e: print('FAIL', x['qid'], repr(e)[:300], flush=True)
    with ThreadPoolExecutor(nw) as ex: list(ex.map(safe, items))
    print(kind.upper() + 'DONE', n[0], f'{time.time()-t0:.0f}s', ark.STATS, flush=True)
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--force']
    run(a[0], int(a[1]) if len(a) > 1 else 12, int(a[2]) if len(a) > 2 else None)
