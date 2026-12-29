import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('executor794',Path(__file__).with_name('executor794_support.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_corrected_rules():assert m.regress()['status']=='passed'

def test_empty_strict_serializes_without_infinity():
 import json
 rows=[dict(frame=j,base=1.,live=1.01,frozen=1.01,flips={'continuous':1}) for j in range(61)]
 out=m.selector(rows,{'continuous'})
 assert out['strict']['frames']==[] and out['strict']['max_frame_error'] is None
 assert out['passed'] and out['selected']=='category'
 json.dumps(out,allow_nan=False)
