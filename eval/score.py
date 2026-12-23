"""Aggregate exactly like Twig's aggregateLME / official print_qa_metrics.py: per-type acc (abstention questions stay in their type),
task-averaged = mean of the 6 type accs, overall = micro over all, abstention = the _abs questions; retrieval recall over non-abstention
questions: turn-level = any has_answer turn among the fragments given to the reader (pack snippets), session-level = any snippet from an
answer session. Also recall@15 on the ranked list (Twig retrieves top-15). Writes result.json + prints a table."""
import json, os, sys
SUF = os.environ.get('LME_SUF', '')   # '_v2' -> judgments_v2.jsonl, packs_v2/, result_v2.json
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
T = ['single-session-user', 'single-session-preference', 'single-session-assistant', 'multi-session', 'temporal-reasoning', 'knowledge-update']
G = {json.loads(l)['qid']: json.loads(l) for l in open(f'{W}/gold.jsonl')}
# v3: LME_JUDG = comma-separated judgment files (relative to W); >1 file -> majority vote (ties/None -> not counted as yes)
JF = [x for x in os.environ.get('LME_JUDG', f'judgments{SUF}.jsonl').split(',') if x]
_JJ = [{json.loads(l)['qid']: json.loads(l) for l in open(f'{W}/{fn}')} for fn in JF]
J = {q: {'label': sum(1 for d in _JJ if d.get(q, {}).get('label')) * 2 > len(_JJ)} for q in set().union(*_JJ)}
by = {t: [] for t in T}; ab = []; allv = []; rec = {'turn': [], 'sess': [], 'turn15': [], 'sess15': [], 'cov_all': [], 'ev_sess_all': []}
rec_t = {t: {'cov_all': [], 'ev_sess_all': []} for t in T}
for qid, g in G.items():
    if qid not in J: continue
    v = 1 if J[qid]['label'] else 0; by[g['type']].append(v); allv.append(v)
    if g['abstention']: ab.append(v); continue
    P = json.load(open(f'{W}/packs{SUF}/{qid}.json')); sn = P['questions'][0]['pack']['snippets']; r15 = P['rank100'][:15]
    at, asd = set(g['answer_turns']), set(g['answer_sids'])
    rec['turn'].append(any(s in at for s in sn)); rec['sess'].append(any(s.rsplit('#', 1)[0] in asd for s in sn))
    rec['turn15'].append(any(s in at for s in r15)); rec['sess15'].append(any(s.rsplit('#', 1)[0] in asd for s in r15))
    if at:   # v3 §1.4: non-saturating fields
        ca = len(at & set(sn)) / len(at); es = asd <= {s.rsplit('#', 1)[0] for s in sn}
        rec['cov_all'].append(ca); rec['ev_sess_all'].append(es); rec_t[g['type']]['cov_all'].append(ca); rec_t[g['type']]['ev_sess_all'].append(es)
acc = {t: (sum(v), len(v), sum(v) / len(v) if v else 0) for t, v in by.items()}
res = {'n': len(allv), 'per_type': acc, 'task_avg': sum(a[2] for a in acc.values() if a[1]) / max(1, sum(1 for a in acc.values() if a[1])),
       'overall': sum(allv) / max(1, len(allv)), 'abstention': (sum(ab), len(ab), sum(ab) / max(1, len(ab))),
       'recall': {k: sum(v) / max(1, len(v)) for k, v in rec.items()}, 'recall_n': len(rec['turn']),
       'recall_by_type': {t: {k: (sum(v) / len(v) if v else None) for k, v in d.items()} for t, d in rec_t.items()}, 'judgments': JF}
OUTF = os.environ.get('LME_OUT') or (f'{W}/result{SUF}.json' if SUF else f'{W}/result.json')
json.dump(res, open(OUTF, 'w'), indent=1)
for t in T: print(f'{t:28s} {acc[t][0]}/{acc[t][1]} = {acc[t][2]:.4f}')
print(f"Task-averaged {res['task_avg']:.4f}  Overall {res['overall']:.4f}  Abstention {res['abstention'][2]:.4f} ({res['abstention'][1]})")
print('recall (reader fragments) turn {turn:.4f} session {sess:.4f} | recall@15 turn {turn15:.4f} session {sess15:.4f}'.format(**res['recall']))
print('cov_all (share of all has_answer turns in pack) {cov_all:.4f}  ev_sess_all (every evidence session has a pack fragment) {ev_sess_all:.4f}'.format(**res['recall']))
for t in T: print(f"  {t:28s} cov_all {res['recall_by_type'][t]['cov_all'] or 0:.4f}  ev_sess_all {res['recall_by_type'][t]['ev_sess_all'] or 0:.4f}")
