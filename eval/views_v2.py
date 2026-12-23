"""v2 reader views = views.py (v5b views over the packs, system/user split for prompt caching) with reader-prompt changes:
 - material note: fragments are whole messages (long ones cut around the match);
 - rule 2: abstain only after searching every fragment, incl. paraphrases / mentions in passing; unsupported premise -> say it isn't
   available, never estimate or guess;
 - rule 5: counts/totals/lists: enumerate every candidate with session date across all fragments first, then filter, dedupe, count;
 - rule 7: 'time anchor' on the question line.
Reads packs_v2/, writes views_v2/<qid>.json."""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = os.environ.get('LME_WORKDIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eval_run')
sys.argv = [sys.argv[0], 'v5']
import make_views_v5 as M5
V = M5.V
C = V.COMMON
def rep(old_start, old_end, new):
    global C
    a = C.index(old_start); b = C.index(old_end, a); C = C[:a] + new + C[b:]
rep('- TIMELINE = every user message', '- TIMELINE = every user message',
    "  Each fragment is the WHOLE original message (a very long one keeps the part around the match, marked …[cut]); lists inside it are complete.\n")
rep('2. Not mentioned is the default.', '3. Who said it.', """2. Search before abstaining. First read EVERY listed fragment in full (user and assistant messages) for the thing asked, including
   paraphrases, synonyms and mentions in passing inside a message about another topic (e.g. "the jacket I picked up at the outlet store"
   answers where the jacket was bought). If any fragment states it, answer from it (briefly note real uncertainty if needed).
   Only if, after that search, no listed fragment states the specific thing asked, start the answer with "The conversation doesn't mention
   <the thing asked>." and you may add one short sentence on the closest related thing that IS stated. If the question assumes something
   the material does not support (an event, a place, a price, a person that is never stated, or stated differently), say that information
   isn't available; never fill the gap with estimates, typical values, general knowledge or a guessed name. A question line marked
   "evidence: low" had weak retrieval: be strict there.
""")
rep('5. Counts ("how many")', '6. Order questions', """5. Counts, totals, sums and lists ("how many", "how much … in total", "list/all the …"): in your reasoning, BEFORE answering, go through
   EVERY fragment in date order and write down every candidate item with its session date and fragment id, including items mentioned in
   passing inside messages about other topics. Relevant items are usually spread over several sessions (often one per session), so check
   each session. Then apply the question's constraints (time range relative to the question date, "currently", the category asked),
   merge duplicates (the same item mentioned again later is one item; an update replaces the earlier value) and count or add up. Count
   only what the user states they did/have/bought (not assistant suggestions; plans only if the question asks about plans). Answer with
   the number (or total) first, then the items with their dates.
""")
rep('7. Time:', 'Work silently', """7. Time: use fragment session dates and the resolved-date hints; compute differences from dates. If the question line has a "time anchor",
   the question's relative time refers to about that date: check the fragments from sessions dated near it first (the event may be
   mentioned in passing in a message about another topic).
""")
V.COMMON = C
OUT_LINE = "\nOUTPUT: there is exactly one question (in QUESTIONS). Reply with only its final answer text (no qid, no JSON, no preamble)."
def system_prompt(): return V.COMMON + V.BENCH['lme'] + OUT_LINE
if __name__ == '__main__':
    os.makedirs(f'{W}/views_v2', exist_ok=True); sp = system_prompt(); n = 0; flags = []
    open(f'{W}/views_v2/_system.txt', 'w').write(sp)
    for fn in sorted(glob.glob(f'{W}/packs_v2/q*.json')):
        P = json.load(open(fn)); qid = P['conv_id']; tmp = f'{W}/views_v2/{qid}.txt'; qs = []
        fl = M5.write_unit(tmp, 'lme', [P], qs)
        txt = open(tmp).read(); head = V.COMMON + V.BENCH['lme']
        assert txt.startswith(head), qid
        user = txt[len(head):].lstrip('\n'); os.remove(tmp)
        anc = P['questions'][0]['pack'].get('anchor')
        if anc:
            L = user.split('\n'); j = max(k for k, l in enumerate(L) if l.startswith(qid + ' | ')); L[j] += f' | time anchor: {anc}'; user = '\n'.join(L)
        json.dump({'qid': qid, 'system': sp, 'user': user, 'route': P['questions'][0]['pack']['route'], 'premise_flag': bool(fl)},
                  open(f'{W}/views_v2/{qid}.json', 'w'), ensure_ascii=False)
        n += 1; flags += list(fl)
    print('views', n, 'premise-flagged', len(flags), 'system chars', len(sp))
