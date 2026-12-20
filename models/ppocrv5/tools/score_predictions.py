"""Evaluate a two-column prediction CSV against the original annotations.
Requires pandas, rapidfuzz and PyICU. ICU 74.2 is the official run version.
"""
import argparse, json, unicodedata
from pathlib import Path
import pandas as pd
import icu
from rapidfuzz.distance import Levenshtein

def norm(s):
    return unicodedata.normalize('NFC', s).replace('\u200b', '')

def words(s):
    # ICU uses UTF-16 positions; slice UnicodeString, not Python code points.
    u=icu.UnicodeString(s)
    bi=icu.BreakIterator.createWordInstance(icu.Locale('km_KH')); bi.setText(u)
    start=bi.first(); out=[]
    for end in bi:
        t=str(u[start:end]); start=end
        if t.strip(): out.append(t) # includes punctuation, same as frozen evaluator
    return out

def script(s):
    km=any('ក'<=c<='៿' and unicodedata.category(c).startswith(('L','M')) for c in s)
    lat=any(c.isalpha() and 'LATIN' in unicodedata.name(c,'') for c in s)
    return 'mixed' if km and lat else 'khmer' if km else 'latin' if lat else 'other'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True)
    a=p.parse_args(); gt=pd.read_csv(a.labels,dtype=str,keep_default_na=False); pr=pd.read_csv(a.predictions,dtype=str,keep_default_na=False)
    gt['line_id']=gt.image.map(lambda x:Path(x).stem)
    if not gt.line_id.is_unique or not pr.line_id.is_unique or set(gt.line_id)!=set(pr.line_id): raise ValueError('Missing, duplicate, or unexpected line IDs')
    df=gt.merge(pr[['line_id','predicted_text']],on='line_id',validate='one_to_one')
    rows=[]
    for r in df.itertuples(index=False):
        t,h=norm(r.text),norm(r.predicted_text); tw,hw=words(t),words(h)
        rows.append(dict(script=script(t),ce=Levenshtein.distance(t,h),nc=len(t),we=Levenshtein.distance(tw,hw),nw=len(tw),se=Levenshtein.distance(t.split(),h.split()),ns=len(t.split()),exact=t==h))
    d=pd.DataFrame(rows)
    def rate(n,m): return 100*int(n)/int(m) if m else None
    def summary(z):
        return dict(samples=len(z),CER_pct=rate(z.ce.sum(),z.nc.sum()),WER_ICU_pct=rate(z.we.sum(),z.nw.sum()),WER_whitespace_pct=rate(z.se.sum(),z.ns.sum()),exact_match_pct=rate(z.exact.sum(),len(z)),char_edits=int(z.ce.sum()),ref_chars=int(z.nc.sum()),word_edits=int(z.we.sum()),ref_words=int(z.nw.sum()))
    print(json.dumps(dict(icu_version=icu.ICU_VERSION,overall=summary(d),by_script={s:summary(d[d.script==s]) for s in ('khmer','latin','mixed','other')}),indent=2))
if __name__=='__main__': main()
