# Standard-library and third-party imports.
import torch, numpy as np, pandas as pd, random, hashlib, json, unicodedata, time, argparse
from pathlib import Path
from torch import nn
from torch.nn import functional as F
# Two-direction neural language model.
class NeuralLM(nn.Module):
    # Build embedding, GRU, dropout and output layers.
    def __init__(self,vocab,emb=48,hidden=96):
        super().__init__(); self.emb=nn.Embedding(vocab,emb,padding_idx=0); self.gru=nn.GRU(emb,hidden,batch_first=True); self.out=nn.Linear(hidden,vocab); self.drop=nn.Dropout(.12)
    # Compute next-token logits.
    def forward(self,x): return self.out(self.drop(self.gru(self.drop(self.emb(x)))[0]))
# Normalize text consistently.
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).replace('\u200b','').split())
# Encode characters to token IDs with an unknown-token fallback.
def encode(s,ids):return [ids.get(c,3) for c in norm(s)]
# Pad sequences into input/target batches, optionally reversed.
def batchify(seq,reverse=False):
    n=max(map(len,seq))+1; x=torch.zeros((len(seq),n),dtype=torch.long); y=x.clone()
    # Fill rows with start/end markers.
    for i,z in enumerate(seq):
        if reverse:z=z[::-1]
        x[i,:len(z)+1]=torch.tensor([1]+z); y[i,:len(z)+1]=torch.tensor(z+[2])
    return x,y
# Train forward and reverse neural LMs on the training split.
def fit(data,folder,epochs=8,threads=2):
    torch.set_num_threads(threads); torch.manual_seed(2026); random.seed(2026)
    chars=(folder/'khmer_dict.txt').read_text().splitlines()+[' ']; ids={c:i+4 for i,c in enumerate(chars)}; vocab=len(ids)+4
    df=pd.read_csv(data/'train.csv',dtype=str,keep_default_na=False)
    # Verify the expected training split fingerprint.
    fingerprint=hashlib.sha256(json.dumps(sorted(df[['image','text','source']].itertuples(index=False,name=None)),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    assert fingerprint=='dbcb337eceea5439b17fdbdef687b0e1da0bb3659f99b751f2f4b58b36b8095c', 'Unexpected train split'
    unique={}
    # Deduplicate texts and weight gold sources higher.
    for r in df.itertuples(index=False):
        t=norm(r.text)
        if t:unique[t]=max(unique.get(t,0),3 if r.source=='khmer_hw_ocr_v1.0_gold' else 1)
    tr=[]; dev=[]
    # Split deterministically by text hash.
    for t,w in unique.items():
        a=encode(t,ids)
        if int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%20==0:dev.append(a)
        else:tr.extend([a]*w)
    print('train sequences',len(tr),'internal dev',len(dev),flush=True)
    models=[NeuralLM(vocab),NeuralLM(vocab)]; opt=torch.optim.AdamW([p for m in models for p in m.parameters()],lr=.003,weight_decay=.001); history=[]; best=float('inf'); beststate=None
    # Run one training or evaluation pass.
    def run(rows,training):
        idx=list(range(len(rows))); random.shuffle(idx) if training else None
        # Sort within windows for less padding, while preserving randomized batches.
        idx=[k for j in range(0,len(idx),512) for k in sorted(idx[j:j+512],key=lambda k:len(rows[k]))]
        sums=0.; count=0
        # Iterate over minibatches in both directions.
        for j in range(0,len(idx),96):
            seq=[rows[k] for k in idx[j:j+96]]; losses=[]; n=0
            if training:opt.zero_grad()
            for d,m in enumerate(models):
                x,y=batchify(seq,bool(d)); pred=m(x); loss=F.cross_entropy(pred.flatten(0,1),y.flatten(),ignore_index=0,reduction='sum'); losses.append(loss); n+=int((y!=0).sum())
            loss=sum(losses); sums+=loss.item(); count+=n
            # Backpropagate and update when training.
            if training:
                (loss/n).backward(); torch.nn.utils.clip_grad_norm_([p for m in models for p in m.parameters()],1.0); opt.step()
        return sums/count
    # Train epoch by epoch and keep the best checkpoint.
    for e in range(epochs):
        start=time.time(); [m.train() for m in models]; a=run(tr,True); [m.eval() for m in models]
        with torch.no_grad(): b=run(dev,False)
        history.append(dict(epoch=e+1,train_nll=a,internal_dev_nll=b,seconds=time.time()-start)); print(history[-1],flush=True)
        if b<best:
            best=b; beststate=[{k:v.detach().clone() for k,v in m.state_dict().items()} for m in models]
            torch.save(dict(states=beststate,chars=chars,emb=48,hidden=96),folder/'neural_lm.pt')
        (folder/'neural_history.json').write_text(json.dumps(history,indent=2))
    return history

# Load trained model states and vocabulary IDs.
def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True); chars=data['chars']; ids={c:i+4 for i,c in enumerate(chars)}; ms=[NeuralLM(len(ids)+4,data['emb'],data['hidden']) for _ in range(2)]
    for m,s in zip(ms,data['states']):m.load_state_dict(s);m.eval()
    return ms,ids
# Score texts under both directional LMs.
@torch.no_grad()
def scores(texts,models,ids,batch=128):
    result=np.zeros((len(texts),2),dtype=np.float64); khids=torch.tensor([i for c,i in ids.items() if '\u1780'<=c<='\u17ff'])
    # Score minibatches and average Khmer-token log-probabilities.
    for j in range(0,len(texts),batch):
        seq=[encode(t,ids) for t in texts[j:j+batch]]
        for d,m in enumerate(models):
            x,y=batchify(seq,bool(d)); logp=m(x).log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1); mask=torch.isin(y,khids); vals=(logp*mask).sum(1)/mask.sum(1).clamp_min(1); result[j:j+len(seq),d]=vals.numpy()
    return result
# Training CLI entry point.
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--folder',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--threads',type=int,default=2); a=p.parse_args();fit(a.data,a.folder,a.epochs,a.threads)
