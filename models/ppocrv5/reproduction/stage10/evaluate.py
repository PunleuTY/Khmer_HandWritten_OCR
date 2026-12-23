# Import shared reproduction helpers and neural scoring module.
from base import *
import neural, torch

# Evaluate predeclared neural rerank configurations and select a winner.
def main():
    torch.set_num_threads(3)
    # Load candidates and score unique texts with the neural LM.
    cs=json.loads((O/'candidates.json').read_text()); all_text=list(dict.fromkeys(t for line in cs for t,s in line)); print('unique candidates',len(all_text),flush=True)
    models,ids=neural.load(S/'neural_lm.pt'); ns=neural.scores(all_text,models,ids); table=dict(zip(all_text,ns));
    # Predeclared 10 configurations; only validation references used for metric calculation and selection.
    configs=[('stage8',0.,0.)]+[(f'bidir_{x}',x/2,x/2) for x in (1,2,4,6,8,12)]+[(f'forward_{x}',x,0.) for x in (2,4)]+[(f'reverse_{x}',0.,x) for x in (2,4)]
    results=[]; all_predictions={}
    # Run each configuration and record validation metrics.
    for name,fw,rv in configs:
        pred=[max(line,key=lambda ts:ts[1]+fw*table[ts[0]][0]+rv*table[ts[0]][1])[0] for line in cs]
        df=pd.DataFrame([score_row(r,t,0.) for r,t in zip(V.itertuples(index=False),pred)]).drop(columns='valid_ratio')
        m=metrics(df); werr=int(df.word_edits.sum()); eligible=bool(m['char_edits']<=548 and werr<=433 and (werr<433 or m['char_edits']<548))
        rec=dict(trial=name,forward_weight=fw,reverse_weight=rv,eligible=eligible,word_edits=werr,**m); results.append(rec);all_predictions[name]=df;print(rec,flush=True)
    # Select the best eligible configuration and write outputs.
    eligible=[r for r in results if r['eligible']]; winner=min(eligible,key=lambda r:(r['word_edits'],r['char_edits'])) if eligible else results[0]
    pd.DataFrame(results).to_csv(O/'stage10_trials.csv',index=False)
    all_predictions[winner['trial']].to_csv(O/'stage10_selected_val_predictions.csv',index=False,encoding='utf-8-sig')
    summary=dict(baseline=results[0],selected=winner,unique_candidates=len(all_text),configurations=len(configs),ocr_training_epochs=0,test_evaluated=False,neural_training_history=json.loads((S/'neural_history.json').read_text()),selection_rule='lowest ICU WER subject to no CER or WER regression, CER tie-break; otherwise Stage 8')
    write_json(O/'stage10_summary.json',summary)
    print('WINNER',winner,flush=True)
# CLI entry point.
if __name__=='__main__': main()
