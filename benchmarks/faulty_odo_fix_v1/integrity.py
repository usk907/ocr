from metrics import *
snap=next(D.glob('source_*'))
root=D.parents[1]
def digest(f):
 return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else 'absent'
hashes=json.loads((D/'baseline_hashes.json').read_text(encoding='utf-8-sig'))
assert all(digest(Path(p))==sha for p,sha in hashes.items())
print(len(hashes),'baseline files unchanged')
files=['main.py','parsers/odometer.py','analysis/reliability.py']
for p in files+['tests/test_reliability.py']:
 assert digest(root/p)==digest(D/'s6'/Path(p).name)
for p in snap.rglob('*.py'):
 rel=p.relative_to(snap)
 if str(rel.as_posix()) not in files and rel.parts[0]!='benchmarks':
  assert digest(p)==digest(root/rel),rel
lines=['Legacy /analyze | local candidate | HOLD for separate approval','',
       'WinSCP transfer list relative to the service application root']
for p in files:
 lines.extend([p,'  candidate SHA-256  '+digest(root/p),'  prior local SHA-256  '+digest(snap/p)])
lines.extend(['',"""No deployment performed. Do not release this build until accuracy, missed tenths and review volume have been addressed and deployment has been approved.

1. Confirm the existing service unit, application root and virtual environment on the target. Check versions and model availability on a matching Linux Python 3.11 staging host with two vCPUs and 1 GiB. Confirm analysis.dashboard.geometry and parse_reading, analysis.decimal_wheel._extract_wheel_core and the installed RapidOCR recognize_txt interface. Local requirements are unchanged. Do not install Windows pins blindly.
2. Record the deployed checksums. Back up all three remote paths with ownership and modes, recording absent files. If remote code differs from the local baseline, reconcile that difference before rollout. Keep the server configuration, secrets, model files, Java service, Nginx and systemd settings intact.
3. Stage only the three listed files over SFTP in binary mode, keeping relative paths. Verify with sha256sum. Exclude tests, the source snapshot, reports, debug images and datasets. Run the full test suite separately in staging. Use the existing credentials and request format for GET /health and POST /analyze with file and doc_type=odometer. Check both decimal references, an LCD, a competing clock and an unreadable case. Verify response schema, review and redo handling with TrackerPal. Load test under real concurrency and monitor process and host memory, latency and OOM events.
4. Only after separate AWS authorization and staging acceptance, drain traffic, stop the confirmed OCR unit, install the staged files with existing ownership and permissions and start the same unit. Verify systemctl status, journalctl logs and repeat smoke checks before restoring traffic. Monitor blank, review, redo and incorrect automatic acceptance rates.
5. Roll back on any failed check, unsafe satisfaction, memory pressure or excessive latency. Drain and stop the same unit. Restore the remote backups and permissions. Move analysis/reliability.py out of the application only if previously absent. Verify original hashes, start the unit and repeat checks before restoring traffic. The local source snapshot is a comparison copy. Prefer the actual pre-release server backup."""])
(D/'deployment_manifest.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(Counter(l['readability'] for l in truth['A']))
