import csv,hashlib,json,os,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent.parent
out=root/'OCR_IMPLEMENTATION_AUDIT'
base=json.loads((out/'initial_file_hashes.json').read_text())
changed=[]
for r,h in base.items():
    p=root/r
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:changed.append(r)
print('Existing hashes checked',len(base),flush=True)
now=set()
for directory,dirs,files in os.walk(root):
    dirs[:]=[d for d in dirs if d not in ('.venv','__pycache__','OCR_IMPLEMENTATION_AUDIT')]
    now.update((Path(directory)/n).relative_to(root).as_posix() for n in files)
with (out/'03_ALL_RULES_INVENTORY.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
ids=[r['Rule ID'] for r in rows]
linecounts={r:len((root/r).read_text(encoding='utf-8-sig',errors='replace').splitlines()) for r in {x['Source file'] for x in rows}}
valid=all(1<=int(x['Line numbers'].split('-')[0])<=int(x['Line numbers'].split('-')[1])<=linecounts[x['Source file']] for x in rows)
git=subprocess.run(['git','status','--porcelain=v1'],cwd=root,capture_output=True,text=True)
v={'initial_git':{'exit_code':128,'error':'Root was not a Git repository'},'final_git':{'exit_code':git.returncode,'error':git.stderr.strip()},'changed_or_missing_existing_files':changed,'new_files_outside_audit':sorted(now-set(base)),'rule_ids_unique':len(ids)==len(set(ids)),'source_locations_valid':valid,'preexisting_files_hashed':len(base),'scope':'All original non-venv/non-bytecode files; dependency sources read without executing service; final audit-only additions excluded'}
(out/'verification.json').write_text(json.dumps(v,indent=2))
with (out/'16_AUDIT_COVERAGE.md').open('a',encoding='utf-8') as f:f.write('\n\nFinal independent verification:\n```json\n'+json.dumps(v,indent=2)+'\n```\n')
reports=sorted(p for p in out.glob('*') if p.suffix in ('.md','.csv','.json'))
(out/'README.md').write_text('# Local OCR audit\n\nRead [final summary](15_FINAL_AUDIT_SUMMARY.md) first. This is a static audit plus exhaustive structural indexing; it is not a complete manual semantic review of all branches.\n\n'+ '\n'.join('- ['+p.name+']('+p.name+')' for p in reports)+'\n\nCounts distinguish structural records from independently validated behavioral rules. No source modifications or service operations were performed.\n',encoding='utf-8')
print(json.dumps(v),flush=True)
