import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('executor794',Path(__file__).with_name('executor794_support.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_corrected_rules():assert m.regress()['status']=='passed'
