import importlib.util
from pathlib import Path
p=Path('benchmarks/urgent_ocr_fix')
spec=importlib.util.spec_from_file_location('validation',p/'run_validation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
records=module.prepare()
names={'odo_0451.jpg','odo_0365.jpg','odo_0765.jpg','ODO V 6.jpg','odo_0160.jpg','odo_0557.jpg','od51.jpg'}
module.run([r for r in records if Path(r['path']).name in names],'affected_final_retest.jsonl',1)
false={'od1.jpg','odo_0139.jpg','odo_0309.jpg','odo_0504.jpg'}
module.run([r for r in records if Path(r['path']).name in false],'default_guard_retest.jsonl',0)
