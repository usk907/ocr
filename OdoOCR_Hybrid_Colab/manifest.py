"""Strict ordered local dataset identity. No selection, sampling or replacement."""
import hashlib,json
from pathlib import Path

def preflight(dataset_root,manifest,expected_count):
    root=Path(dataset_root).expanduser().resolve();path=Path(manifest).expanduser().resolve()
    raw=path.read_bytes()  # Missing manifest raises explicitly.
    document=json.loads(raw)
    entries=document
    if isinstance(document,dict):
        keys=[k for k in ('images','samples') if k in document]
        if len(keys)!=1:raise ValueError('Manifest object requires exactly one images or samples array')
        entries=document[keys[0]]
    if not isinstance(entries,list) or len(entries)!=expected_count:
        raise ValueError(f'Explicit unique {expected_count}-image manifest required')
    records=[];seen=set()
    for index,entry in enumerate(entries):
        if isinstance(entry,str):relative=entry;filename=None
        elif isinstance(entry,dict):
            keys=[k for k in ('relative_path','dataset_relative_path','path') if k in entry]
            if len(keys)!=1:raise ValueError(f'Entry {index}: exactly one relative_path/dataset_relative_path/path required')
            relative=entry[keys[0]];filename=entry.get('filename')
        else:raise ValueError(f'Entry {index}: expected path string or object')
        if not isinstance(relative,str) or not relative.strip():raise ValueError(f'Entry {index}: empty path')
        relative=relative.replace('\\','/')
        if Path(relative).is_absolute() or ':' in relative:raise ValueError(f'Entry {index}: dataset-relative path required')
        image=(root/relative).resolve()
        if not image.is_relative_to(root):raise ValueError(f'Entry {index}: path escapes dataset root')
        if not image.is_file():raise FileNotFoundError(f'Entry {index}: image does not exist: {relative}')
        if image in seen:raise ValueError(f'Entry {index}: duplicate image: {relative}')
        seen.add(image)
        if filename is not None and filename!=image.name:raise ValueError(f'Entry {index}: filename/path mismatch')
        image_hash=hashlib.sha256(image.read_bytes()).hexdigest()
        if isinstance(entry,dict) and entry.get('sha256') and entry['sha256'].lower()!=image_hash:
            raise ValueError(f'Entry {index}: declared image SHA-256 mismatch')
        records.append({'index':index,'relative_path':image.relative_to(root).as_posix(),
                        'filename':image.name,'sha256':image_hash,'absolute_path':str(image)})
    ordered=[{k:r[k] for k in ('index','relative_path','sha256')} for r in records]
    return {'manifest_sha256':hashlib.sha256(raw).hexdigest(),
            'ordered_dataset_sha256':hashlib.sha256(json.dumps(ordered,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),
            'count':len(records),'images':records}
