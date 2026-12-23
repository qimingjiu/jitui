"""LongMemEval-S (cleaned, official HF xiaowu0162/longmemeval-cleaned) -> Jitui conv files, all 500 questions.
Same conversion as jitui/prep_data.py lme(): sessions sorted by date, opaque session ids s01.., opaque question ids (q000..),
answer-leaking fields (has_answer, answer_session_ids, '_abs' suffix) kept OUT of the conv files; they go to gold.jsonl only
(read only by score.py / judge.py)."""
import json, os, sys
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
L = json.load(open(f'{W}/data/longmemeval_s_cleaned.json'))
os.makedirs(f'{W}/convs', exist_ok=True)
G = open(f'{W}/gold.jsonl', 'w')
for n, q in enumerate(L):
    qid = f'q{n:03d}'
    sess = []
    for osid, date, s in zip(q['haystack_session_ids'], q['haystack_dates'], q['haystack_sessions']):
        turns = [{'tid': i, 'role': m['role'], 'speaker': m['role'], 'text': m['content'], '_ha': bool(m.get('has_answer'))} for i, m in enumerate(s)]
        sess.append({'osid': osid, 'date': date, 'turns': turns})
    sess.sort(key=lambda s: s['date'])   # stable: same-date ties keep haystack order
    ans_sids, ans_turns = [], []
    for k, s in enumerate(sess):
        s['sid'] = f's{k+1:02d}'
        if s['osid'] in set(q['answer_session_ids']): ans_sids.append(s['sid'])
        for t in s['turns']:
            if t.pop('_ha'): ans_turns.append(f"{s['sid']}#{t['tid']}")
        del s['osid']
    json.dump({'bench': 'lme', 'conv_id': qid, 'sessions': sess,
               'questions': [{'qid': qid, 'question': q['question'], 'qdate': q['question_date']}]}, open(f'{W}/convs/{qid}.json', 'w'), ensure_ascii=False)
    G.write(json.dumps({'qid': qid, 'question_id': q['question_id'], 'type': q['question_type'], 'abstention': q['question_id'].endswith('_abs'),
                        'question': q['question'], 'answer': q['answer'], 'question_date': q['question_date'],
                        'answer_sids': ans_sids, 'answer_turns': ans_turns}, ensure_ascii=False) + '\n')
G.close(); print('prepped', len(L))
