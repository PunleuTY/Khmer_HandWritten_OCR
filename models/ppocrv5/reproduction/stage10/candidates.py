# Import shared reproduction constants and helpers.
from base import *
# Score LM beam candidates for one validation line.
def worker(i):
    cs=lm_candidates(P[i],ACTIVE_LM,spec['alpha'],spec['beta'],spec['beam'],spec['topk'])
    scored=[]
    # Add lexical and reverse-LM bonuses to each candidate.
    for t,s in cs:
        v=s+spec['gamma']*ACTIVE_WORD.score(t)+spec['reverse']*hybrid_reverse_score(t)
        scored.append((t,v))
    return i,scored
# Parallel candidate generation entry point.
if __name__=='__main__':
    out=[None]*len(V)
    # Generate and collect candidates with a forked worker pool.
    with mp.get_context('fork').Pool(args.workers) as pool:
        for j,(i,cs) in enumerate(pool.imap_unordered(worker,range(len(V)),chunksize=1)):
            out[i]=cs
            if (j+1)%20==0: print('candidate lines',j+1,flush=True)
    # Save candidates and validate baseline metrics.
    write_json(O/'candidates.json',out)
    pred=[max(cs,key=lambda x:x[1])[0] for cs in out]
    df=pd.DataFrame([score_row(r,t,0.) for r,t in zip(V.itertuples(index=False),pred)])
    print(metrics(df),flush=True)
    assert df.char_edits.sum()==548 and df.word_edits.sum()==433
