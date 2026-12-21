import csv, json, math, statistics, hashlib
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
base=D.parent/'faulty_odo_analysis'
def records(p):
    return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def save(name,rows):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def load(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
truth={'A':load(base/'ground_truth.csv'),'B':load(D/'validation_labels.csv')}
before={'A':records(base/'batch_results.jsonl'),'B':records(D/'baseline_B.jsonl'),'C':records(D/'baseline_C.jsonl')}
truth['C']=[dict(expected=e,sha256=r['sha256'],readability='Clearly readable') for r,e in zip(before['C'],['8429.5','27722.4'])]
dev={r['sha256'] for r in records(D/'s1_dev.jsonl')}
def assess(record,label):
    assert record['sha256']==label['sha256']
    result=record.get('result',{})
    odo=(result.get('extractedData') or {}).get('odometer') or {}
    c=next((c for c in result.get('candidateParameters',[]) if c['field']=='odometer'),{})
    actual=odo.get('value')
    expected=float(label['expected']) if label['expected'] else None
    redo=result.get('redoRequired') is True
    review=odo.get('requiresReview') is True
    sat=result.get('redoRequired') is False and actual is not None and not review
    outcome='error' if record['error'] else 'blank' if actual is None else 'unverified' if expected is None else 'exact' if actual==expected else 'wrong'
    return dict(value=actual,outcome=outcome,level=odo.get('level'),review=review,redo=redo,satisfied=sat,
        false_high=outcome=='wrong' and odo.get('level')=='high',
        rejected=expected is not None and redo and c.get('value')==expected and actual is None,
        decimal_error=outcome=='wrong' and (round(actual*10,5)==expected or round(expected*10,5)==actual),
        candidate=c.get('value'),decimal_status=c.get('decimalStatus'),confidence=c.get('confidence'),
        chosen=result.get('passUsed'),seconds=result.get('processingTimeSec',record.get('elapsed')),
        peak=record.get('peakMB'),error=record.get('error'),message=result.get('message'))
def summary(dataset,stage,rows):
    count=Counter(r['outcome'] for r in rows)
    expected=sum(r.get('verified',False) for r in rows)
    times=sorted(r['seconds'] for r in rows)
    return dict(dataset=dataset,stage=stage,n=len(rows),verified=expected,exact=count['exact'],
        accuracy_pct=round(100*count['exact']/expected,2) if expected else None,wrong=count['wrong'],
        blank=count['blank'],unverified_return=count['unverified'],exceptions=count['error'],
        **{key:sum(r[key] for r in rows) for key in ('false_high','rejected','decimal_error','review','redo','satisfied')},
        false_satisfied=sum(r['satisfied'] and r['outcome']=='wrong' for r in rows),
        exact_satisfied=sum(r['satisfied'] and r['outcome']=='exact' for r in rows),
        review_pct=round(100*sum(r['review'] for r in rows)/len(rows),2),
        redo_pct=round(100*sum(r['redo'] for r in rows)/len(rows),2),
        mean=round(statistics.mean(times),3),median=round(statistics.median(times),3),
        p95=times[math.ceil(.95*len(times))-1],maximum=max(times),peak_MiB=max((r['peak'] for r in rows if r['peak']),default=None))
def measured(records_,labels):
    return [dict(assess(r,l),verified=bool(l['expected'])) for r,l in zip(records_,labels,strict=True)]
if __name__=='__main__':
 for ds in ('A','B','C'):
    print(ds,summary(ds,'before',measured(before[ds],truth[ds])))
 for stage in ['s1','s2','s3','s4','s5','s5b']:
    cases=records(D/(stage+'_dev.jsonl'))
    labels=[l for l in truth['A'] if l['sha256'] in dev]
    print(stage,summary('dev',stage,measured(cases,labels))['exact'])

