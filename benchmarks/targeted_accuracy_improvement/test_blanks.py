import sys,importlib.util,json
from pathlib import Path
p=Path('benchmarks/targeted_accuracy_improvement')
spec=importlib.util.spec_from_file_location('target_run',p/'run_validation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
names={'od44.jpg','od80.jpg','od15.jpg','odo_0673.jpg','odo_0674.jpg','odo_0275.jpg',
       'odo_0075.jpg','ODO V 15.jpg','ODO V 32.jpg','od92.jpg','ODO VIK 015.jpg','odo_0171.jpg'}
records=json.loads((p/'manifest.json').read_text())
m.run([r for r in records if Path(r['path']).name in names],'blank_digital_development.jsonl')
