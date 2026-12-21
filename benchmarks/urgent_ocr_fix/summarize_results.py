"""Summarize the completed urgent API validation."""
import csv,json,statistics
from decimal import Decimal,InvalidOperation
from pathlib import Path
OUT=Path(__file__).resolve().parent
def write_csv(name,rows,fields):
 with (OUT/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def md(name,text):(OUT/name).write_text(text,encoding='utf8')
def odo(body):return body.get('extractedData',{}).get('odometer') or {}
def equals(a,b):
 try:return Decimal(str(a))==Decimal(str(b))
 except (InvalidOperation,TypeError,ValueError):return False
def accepted(body):
 item=odo(body)
 return item.get('value') is not None and item.get('requiresReview') is False and body.get('redoRequired') is False
def main():
 data=list(map(json.loads,(OUT/'final_results.jsonl').open(encoding='utf8')))
 assert len(data)==107 and len({r['sha256'] for r in data})==107
 assert sum(r['group']=='failed54' for r in data)==54
 assert sum(r['group']=='correct53' for r in data)==53
 rows=[]
 for r in data:
  a,b=odo(r['baseline']),odo(r['response'])
  rows.append({'image':Path(r['path']).name,'sha256':r['sha256'],'group':r['group'],'expected':r['expected'],
   'old_value':a.get('value'),'new_value':b.get('value'),
   'old_correct':equals(a.get('value'),r['expected']),'new_correct':equals(b.get('value'),r['expected']),
   'old_confidence':a.get('confidence'),'new_confidence':b.get('confidence'),
   'old_level':a.get('level'),'new_level':b.get('level'),
   'old_review':a.get('requiresReview'),'new_review':b.get('requiresReview'),
   'old_redo':r['baseline'].get('redoRequired'),'new_redo':r['response'].get('redoRequired'),
   'old_auto_accept':accepted(r['baseline']),'new_auto_accept':accepted(r['response']),
   'old_trial':r['baseline'].get('passUsed'),'new_trial':r['response'].get('passUsed'),
   'http':r['http'],'old_api_seconds':r['baseline'].get('processingTimeSec'),
   'new_api_seconds':r['response'].get('processingTimeSec'),'wall_seconds':r['seconds'],
   'wheel_proposals':r['log'].count('[OCR-WHEEL-SUPPORT]'),
   'experimental_errors':r['log'].count('[OCR-EXPERIMENTAL-ERROR]')})
 fields=list(rows[0]);write_csv('before_after.csv',rows,fields)
 recovered=[r for r in rows if r['new_correct'] and not r['old_correct']]
 wrong=[r for r in rows if not r['new_correct'] and r['new_value'] is not None]
 blank=[r for r in rows if r['new_value'] is None]
 regressions=[r for r in rows if r['old_correct'] and not r['new_correct']]
 false=[r for r in rows if r['new_auto_accept'] and not r['new_correct']]
 for name,subset in [('correctly_recovered.csv',recovered),('remaining_incorrect.csv',wrong),
                     ('remaining_blank.csv',blank),('numerical_regressions.csv',regressions),
                     ('false_automatic_acceptances.csv',false)]:
  write_csv(name,subset,fields)
 latency=[r['wall_seconds'] for r in rows]
 deltas=[r['new_api_seconds']-r['old_api_seconds'] for r in rows if r['new_api_seconds'] is not None and r['old_api_seconds'] is not None]
 p95=sorted(latency)[int(.95*(len(latency)-1))]
 old_false=sum(r['old_auto_accept'] and not r['old_correct'] for r in rows)
 summary={'images':107,'http_200':sum(r['http']==200 for r in rows),
          'old_correct':sum(r['old_correct'] for r in rows),'new_correct':sum(r['new_correct'] for r in rows),
          'recovered':len(recovered),'remaining_incorrect':len(wrong),'remaining_blank':len(blank),
          'numerical_regressions':len(regressions),'old_false_auto_accept':old_false,'new_false_auto_accept':len(false),
          'review_changes':sum(r['old_review']!=r['new_review'] for r in rows),
          'confidence_changes':sum(r['old_confidence']!=r['new_confidence'] for r in rows),
          'redo_changes':sum(r['old_redo']!=r['new_redo'] for r in rows),
          'wheel_requests':sum(r['wheel_proposals']>0 for r in rows),
          'wheel_proposals':sum(r['wheel_proposals'] for r in rows),
          'experimental_errors':sum(r['experimental_errors'] for r in rows),
          'wall_mean_seconds':statistics.mean(latency),'wall_p95_seconds':p95,
          'wall_max_seconds':max(latency),'historical_api_mean_delta_seconds':statistics.mean(deltas)}
 for field in ('review','confidence','redo'):
  summary['correct53_'+field+'_changes']=sum(r['group']=='correct53' and r['old_'+field]!=r['new_'+field] for r in rows)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 recovery_lines='\n'.join(f"- {r['image']} changed from {r['old_value']} to {r['new_value']}." for r in recovered)
 md('results.md',f"""# Urgent OCR results

The final 107-image run enabled the experimental flag. All reference labels are the existing provisional benchmark labels.

- Exact readings changed from {summary['old_correct']}/107 to {summary['new_correct']}/107.
- Recovered {len(recovered)} of the 54 failures.
- Numerical regressions numbered {len(regressions)}.
- Simulated false acceptances changed from {old_false} to {len(false)}.
- Remaining incorrect nonblank readings numbered {len(wrong)} and blank readings numbered {len(blank)}.
- HTTP 200 responses numbered {summary['http_200']}/107.

{recovery_lines}

The 53 correct references had {summary['correct53_review_changes']} review changes, {summary['correct53_confidence_changes']} confidence changes and {summary['correct53_redo_changes']} redo changes. Before-and-after fields are recorded for every image.

Wall time averaged {statistics.mean(latency):.3f} s, P95 {p95:.3f} s and maximum {max(latency):.3f} s. Model support was considered on {summary['wheel_requests']} requests with {summary['wheel_proposals']} bounded proposals. Historical API processing time changed by {statistics.mean(deltas):+.3f} s on average. Historical timings are not a paired performance experiment. There were {summary['experimental_errors']} experimental exceptions.

[Before and after](before_after.csv) · [Recovered](correctly_recovered.csv) · [Remaining incorrect](remaining_incorrect.csv) · [Remaining blank](remaining_blank.csv) · [Regressions](numerical_regressions.csv) · [False acceptances](false_automatic_acceptances.csv)
""")
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

