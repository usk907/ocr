from metrics import *
folder=D/'s5b_full'
files=['reference_results.jsonl','batch_results.jsonl','regression_results.jsonl','debug_images','final.log']
assert D.is_relative_to(Path.cwd().resolve()) and not folder.exists()
for name,n in zip(files,[2,82,128]):
 assert len(records(D/name))==n
for name in files:
 assert (D/name).resolve().parent==D
folder.mkdir()
for name in files:
 (D/name).rename(folder/name)
