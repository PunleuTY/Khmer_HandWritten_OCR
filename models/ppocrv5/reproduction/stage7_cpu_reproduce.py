# Reproduction script: Python 3.13, numpy, pandas, rapidfuzz and system ICU 76.
# Run on Linux with ICU 76 installed. Input ZIP must be trusted.
# Standard-library and third-party imports for CPU reproduction.
import os, sys, json, hashlib, zipfile, math, time, unicodedata, ctypes as ct, multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
import argparse
# Parse input/output paths and resolve them.
parser=argparse.ArgumentParser(description='Stage 7 cached OCR decoder study; no test labels or GPU required.')
parser.add_argument('--input-dir',type=Path,required=True,help='Contains train.csv, val.csv, selected.zip, validation_probabilities.npz, selected_val_predictions.csv')
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args(); D=args.input_dir.resolve(); O=args.output_dir.resolve(); O.mkdir(parents=True,exist_ok=True)
# Extract the selected model bundle and verify its file hashes.
with zipfile.ZipFile(D/'selected.zip') as z:z.extractall(O)
S=O/'selected'; selection=json.loads((S/'selection.json').read_text()); print('hashes',[(n,hashlib.sha256((S/n).read_bytes()).hexdigest()==selection[k]) for n,k in [('model.pdparams','weights_sha256'),('language_model.json','language_model_sha256')]],flush=True)
# Set up decoder vocabulary, text normalization, and ICU 76 bindings.
DECODER=SimpleNamespace(character=['blank']+(S/'khmer_dict.txt').read_text().splitlines()+[' ']); assert len(DECODER.character)==184
norm=lambda s:unicodedata.normalize('NFC',s).replace('\u200b','')
lib=ct.CDLL('libicui18n.so.76')
# Resolve ICU symbol names and signatures.
def fn(name,args,ret):
 f=getattr(lib,name+'_76'); f.argtypes=args; f.restype=ret; return f
op=fn('ubrk_open',[ct.c_int,ct.c_char_p,ct.c_void_p,ct.c_int,ct.POINTER(ct.c_int)],ct.c_void_p)
close=fn('ubrk_close',[ct.c_void_p],None); first=fn('ubrk_first',[ct.c_void_p],ct.c_int); next_=fn('ubrk_next',[ct.c_void_p],ct.c_int)
# Tokenize text into ICU words for exact Khmer word boundaries.
def words(s):
 b=s.encode('utf-16-le'); buf=ct.create_string_buffer(b); err=ct.c_int(0); it=op(1,b'km_KH',buf,len(b)//2,ct.byref(err)); assert err.value<=0 and it
 # Collect non-empty word slices from ICU break iterator.
 try:
  start=first(it); result=[]
  while (end:=next_(it))!=-1:
   t=b[start*2:end*2].decode('utf-16-le'); start=end
   if t.strip():result.append(t)
  return result
 finally:close(it)
# Shared helpers for writing JSON and marking the abstract decode hook.
def write_json(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2))
def decode_spec(*a):raise NotImplementedError
# Character n-gram model with interpolated backoff. Only Khmer tokens receive a prior.
from collections import Counter, defaultdict
from functools import lru_cache
STORY_SHA='1edd871e06ba6fbfa7f3a4583a7099c6ebbdca64992a2a5b7da040c48d997e2f'
ALPHABET=set(DECODER.character[1:])
KHMER={c for c in ALPHABET if len(c)==1 and '\u1780'<=c<='\u17ff'}

# Normalize whitespace for language-model training text.
def corpus_norm(s):
    return ' '.join(norm(s).split())

# Character-level n-gram language model with interpolated backoff.
class CharLM:
    # Initialize order, counts, and per-context totals.
    def __init__(self,counts=None,order=4):
        self.order=int(order)
        assert 2<=self.order<=7
        self.counts=counts if counts is not None else {}
        self.totals={h:sum(row.values()) for h,row in self.counts.items()}
    # Fit weighted character n-grams from the training corpus.
    @classmethod
    def fit(cls,weighted_texts,order=4):
        counts=defaultdict(Counter)
        for text,weight in weighted_texts:
            h=''
            for c in corpus_norm(text):
                if c not in ALPHABET:
                    h=''; continue  # unsupported characters are boundaries, not silently deleted
                if c in KHMER:
                    for size in range(min(order-1,len(h))+1):
                        counts[h[-size:] if size else ''][c]+=weight
                h=(h+c)[-(order-1):]
        return cls({h:dict(row) for h,row in counts.items()},order)
    # Score the next character with interpolated absolute discounting.
    @lru_cache(maxsize=200000)
    def logprob(self,h,c):
        h=h[-(self.order-1):]
        p=(self.counts.get('',{}).get(c,0)+0.5)/(self.totals.get('',0)+0.5*len(KHMER))
        for size in range(1,len(h)+1):
            ctx=h[-size:]; total=self.totals.get(ctx,0)
            if total:
                p=(self.counts[ctx].get(c,0)+12.0*p)/(total+12.0)
        return math.log(max(p,1e-30))
    # Persist the LM counts and smoothing parameters to JSON.
    def save(self,path):
        write_json(path,{'order':self.order,'smoothing':12.0,'counts':self.counts})
    # Load a saved LM and validate its parameters.
    @classmethod
    def load(cls,path):
        obj=json.loads(Path(path).read_text(encoding='utf-8'))
        assert 2<=obj['order']<=7 and obj['smoothing']==12.0
        return cls(obj['counts'],obj['order'])

NEG=-float('inf')
# Add two log-probabilities while handling negative infinity.
def ladd(a,b):
    if a==NEG: return b
    if b==NEG: return a
    return max(a,b)+math.log1p(math.exp(-abs(a-b)))

# Decode probabilities with CTC beam search and optional character LM scoring.
def lm_candidates(p,lm,alpha,beta,beam_size=5,topk=8):
    # Rank by log P_CTC + alpha log P_LM + beta * Khmer output length.
    # Keep pure acoustic masses separate from the deterministic prefix bonus.
    # Apply LM exactly once per new output symbol, never on blank or collapsed repeat.
    logp=np.log(np.maximum(p,1e-30)); beams={(): (0.,NEG,0.)}
    chars=DECODER.character
    for row in logp:
        ids=[int(i) for i in np.argsort(row)[-topk:] if i!=0]; nxt={}
        # Merge acoustic and LM scores for one beam prefix.
        def add(k,b=NEG,n=NEG,bonus=0.):
            a,c,_=nxt.get(k,(NEG,NEG,bonus)); nxt[k]=(ladd(a,b),ladd(c,n),bonus)
        for prefix,(pb,pn,bonus) in beams.items():
            total=ladd(pb,pn); add(prefix,b=total+float(row[0]),bonus=bonus)
            hist=''.join(chars[j] for j in prefix[-(lm.order-1):])
            for c in set(ids)|({prefix[-1]} if prefix else set()):
                v=float(row[c]); symbol=chars[c]
                if prefix and c==prefix[-1]:
                    add(prefix,n=pn+v,bonus=bonus)
                    mass=pb+v
                else: mass=total+v
                if mass==NEG: continue
                delta=alpha*lm.logprob(hist,symbol)+beta if alpha and symbol in KHMER else 0.
                add(prefix+(c,),n=mass,bonus=bonus+delta)
        # Keep only the best beam prefixes at each time step.
        beams=dict(sorted(nxt.items(),key=lambda kv:ladd(kv[1][0],kv[1][1])+kv[1][2],reverse=True)[:beam_size])
    ranked=sorted(beams.items(),key=lambda kv:ladd(kv[1][0],kv[1][1])+kv[1][2],reverse=True)
    return [(''.join(chars[i] for i in k),float(ladd(v[0],v[1])+v[2])) for k,v in ranked]

# Return the top transcription from LM beam search.
def lm_beam(p,lm,alpha,beta,beam_size=5,topk=8):
    return lm_candidates(p,lm,alpha,beta,beam_size,topk)[0][0]

# Soft Khmer lexical prior, never a hard dictionary constraint. ICU word boundaries
# are used for both candidate scoring and the unchanged official ICU WER metric.
@lru_cache(maxsize=20000)
def cached_words(text): return tuple(words(norm(text)))

# Check whether a token contains Khmer letters or combining marks.
def khmer_word(t):
    return any(c in KHMER and unicodedata.category(c).startswith(('L','M')) for c in t)

# Soft unigram/bigram prior over Khmer words.
class WordPrior:
    # Initialize unigram and bigram count tables.
    def __init__(self,uni=None,bi=None):
        self.uni=uni or {}; self.bi=bi or {}
    # Fit weighted word counts from tokenized training text.
    @classmethod
    def fit(cls,weighted):
        u=Counter(); b=defaultdict(Counter)
        for text,weight in weighted:
            prev=None
            for token in cached_words(text):
                if not khmer_word(token): prev=None; continue
                u[token]+=weight
                if prev is not None: b[prev][token]+=weight
                prev=token
        return cls(dict(u),{k:dict(v) for k,v in b.items()})
    # Score text with bounded unigram and bigram priors.
    def score(self,text):
        vals=[]; prev=None
        for token in cached_words(text):
            if not khmer_word(token): prev=None; continue
            # Bounded soft evidence for observed words and adjacent words.
            u=min(5.0,math.log1p(self.uni.get(token,0)))
            b=min(5.0,math.log1p(self.bi.get(prev,{}).get(token,0))) if prev is not None else 0.
            vals.append(u+0.5*b); prev=token
        return sum(vals)/max(1,len(vals))
    # Save word-prior counts to JSON.
    def save(self,path): write_json(path,{'unigram':self.uni,'bigram':self.bi})
    # Load word-prior counts from JSON.
    @classmethod
    def load(cls,path):
        obj=json.loads(Path(path).read_text(encoding='utf-8')); return cls(obj['unigram'],obj['bigram'])

# Apply optional lexical or MBR reranking to candidate decodes.
def rerank(candidates,spec,word_prior=None):
    # Candidate-only decisions: no ground-truth text is available here.
    mode=spec.get('rerank','none')
    if mode=='none': return candidates[0][0]
    if mode=='lexical':
        assert word_prior is not None
        # Blend acoustic score with soft word-prior evidence.
        return max(candidates,key=lambda c:c[1]+float(spec['gamma'])*word_prior.score(c[0]))[0]
    assert mode=='mbr'
    # Approximate posterior expected error over the finite beam, with a softmax
    # temperature to temper overconfidence. Candidate texts are pseudo-references,
    # not true labels; this is a heuristic, not a guaranteed WER improvement.
    scores=np.array([v for _,v in candidates],dtype=np.float64); scores=(scores-scores.max())/float(spec.get('temperature',2.0))
    weights=np.exp(scores); weights/=weights.sum()
    texts=[norm(t) for t,_ in candidates]; toks=[cached_words(t) for t in texts]
    # Estimate expected edit risk against weighted pseudo-references.
    risks=[]
    for i,t in enumerate(texts):
        risks.append(sum(float(w)*(Levenshtein.distance(toks[j],toks[i])/max(1,len(toks[j]))+float(spec.get('char_risk',0.25))*Levenshtein.distance(texts[j],t)/max(1,len(texts[j]))) for j,w in enumerate(weights)))
    return candidates[min(range(len(risks)),key=lambda i:(risks[i],-candidates[i][1]))][0]

# Active decoder state and dispatch wrapper.
base_decode_spec=decode_spec
ACTIVE_LM=None
ACTIVE_WORD=None
# Dispatch to baseline or active LM/reranking decoder.
def decode_spec(prob,spec):
    if spec['decoder'] not in ('lm_beam5_top8','advanced_lm'): return base_decode_spec(prob,spec)
    assert ACTIVE_LM is not None
    beam=int(spec.get('beam',5)); topk=int(spec.get('topk',8))
    return rerank(lm_candidates(prob,ACTIVE_LM,float(spec['alpha']),float(spec['beta']),beam,topk),spec,ACTIVE_WORD)


# Compute per-line edit counts for validation scoring.
def score_row(r,pred,ratio):
    gt=norm(r.text); pred=norm(pred); rw=words(gt); pw=words(pred)
    edits=Levenshtein.editops(gt,pred)
    return dict(image=r.image,reference=gt,prediction=pred,exact=int(gt==pred),char_edits=len(edits),ref_chars=len(gt),word_edits=Levenshtein.distance(rw,pw),ref_words=len(rw),space_word_edits=Levenshtein.distance(gt.split(),pred.split()),space_ref_words=len(gt.split()),deletions=sum(e.tag=='delete' for e in edits),insertions=sum(e.tag=='insert' for e in edits),substitutions=sum(e.tag=='replace' for e in edits),valid_ratio=float(ratio))

# Aggregate per-line edit counts into CER, WER, and exact-match metrics.
def metrics(df):
    assert df.ref_chars.sum()>0 and df.ref_words.sum()>0
    return dict(samples=len(df),CER_pct=100*df.char_edits.sum()/df.ref_chars.sum(),WER_ICU_km_pct=100*df.word_edits.sum()/df.ref_words.sum(),WER_whitespace_pct=100*df.space_word_edits.sum()/df.space_ref_words.sum(),exact_match_accuracy_pct=100*df.exact.mean(),char_edits=int(df.char_edits.sum()),deletions=int(df.deletions.sum()),insertions=int(df.insertions.sum()),substitutions=int(df.substitutions.sum()),icu_version='76 (local)')


# Load validation data and verify cached predictions and fingerprints.
V=pd.read_csv(D/'val.csv',keep_default_na=False,dtype=str); T=pd.read_csv(D/'train.csv',keep_default_na=False,dtype=str); prev=pd.read_csv(D/'selected_val_predictions.csv',keep_default_na=False); assert list(V.image)==list(prev.image)
rows=sorted(V[['image','text','source']].itertuples(index=False,name=None)); assert hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==selection['val_fingerprint']
P=np.load(D/'validation_probabilities.npz')['probabilities']; assert P.shape==(194,192,184) and np.isfinite(P).all() and P.min()>=0 and np.allclose(P.sum(-1),1,atol=.002)
print('cache checked',P.shape,flush=True)
# Score cached validation predictions as a baseline.
loc=pd.DataFrame([score_row(r,p,ratio) for r,p,ratio in zip(V.itertuples(index=False),prev.prediction,prev.valid_ratio)])
print('local baseline metrics',metrics(loc),'per line differences',sum(loc.word_edits!=prev.word_edits),sum(loc.ref_words!=prev.ref_words),flush=True)
# Build weighted training-text corpus for language models.
train_text={}
for r in T.itertuples(index=False):
 t=corpus_norm(r.text); w=8 if r.source=='khmer_hw_ocr_v1.0_gold' else 1
 if t:train_text[t]=max(w,train_text.get(t,0))
# Fit and save language models and word priors.
weighted=list(train_text.items()); models={5:CharLM.load(S/'language_model.json'),6:CharLM.fit(weighted,6),7:CharLM.fit(weighted,7)}; assert models[5].counts==CharLM.fit(weighted,5).counts
for k in [6,7]:models[k].save(O/f'lm{k}.json')
wp=WordPrior.fit(weighted); wp.save(O/'word_prior.json')
print('model contexts',[(k,len(m.counts)) for k,m in models.items()],flush=True)
# Evaluate one decoder configuration and its reranking variants.
def job(cfg):
 # Prepare the decoder specification and LM for this configuration.
 name,order,alpha,beta,beam,topk=cfg; start=time.monotonic(); lm=models[order]; spec=dict(width=1536,stretch=1.5,decoder='advanced_lm',alpha=alpha,beta=beta,lm_source='train_only',order=order,beam=beam,topk=topk)
 # Generate beam candidates for all validation rows.
 cands=[lm_candidates(p,lm,alpha,beta,beam,topk) for p in P]
 out=[]
 # Evaluate baseline plus optional lexical/MBR reranking variants.
 variants=[('',{}),('_lex1',dict(rerank='lexical',gamma=1.0)),('_lex2',dict(rerank='lexical',gamma=2.0)),('_mbr',dict(rerank='mbr',temperature=2.0,char_risk=.25))] if name!='baseline' else [('',{})]
 # Score each variant and save its per-line results.
 for suffix,extra in variants:
  sp=dict(spec,**extra); pred=[rerank(c,sp,wp) for c in cands]; df=pd.DataFrame([score_row(r,t,ratio) for r,t,ratio in zip(V.itertuples(index=False),pred,prev.valid_ratio)]); q=metrics(df); q.update(name=name+suffix,spec=sp); out.append(q); df.to_csv(O/(name+suffix+'.csv'),index=False,encoding='utf-8-sig')
 # Compute oracle best-candidate edit bounds.
 ce=we=0
 for r,c in zip(V.itertuples(index=False),cands):
  gt=norm(r.text); gw=words(gt); ce+=min(Levenshtein.distance(gt,norm(t)) for t,_ in c); we+=min(Levenshtein.distance(gw,words(norm(t))) for t,_ in c)
 # Save configuration results and oracle summary.
 write_json(O/(name+'.json'),dict(trials=out,oracle=dict(char_edits=ce,word_edits=we),seconds=time.monotonic()-start)); print(name,[(q['name'],round(q['CER_pct'],3),round(q['WER_ICU_km_pct'],3)) for q in out],'oracle',ce,we,'seconds',round(time.monotonic()-start),flush=True)
 return out
# Run all decoder configurations in parallel.
if __name__=='__main__':
 cfgs=[('baseline',5,.45,1.125,12,12),('order6',6,.45,1.125,12,12),('order7',7,.45,1.125,12,12),('wide5',5,.45,1.125,24,12),('strong5',5,.55,1.375,12,12),('strong6',6,.55,1.375,12,12),('length5',5,.45,1.35,12,12),('wide48_5',5,.45,1.125,48,12),('wide24_6',6,.45,1.125,24,12)]
 with mp.get_context('fork').Pool(4) as pool: pool.map(job,cfgs)
