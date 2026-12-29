from pathlib import Path
p=Path('scripts/post780base.py');t=p.read_text();t=t.replace("X763 / f'outputs/{RULE}/{d}","X763 / f'outputs/{d}").replace("X775 / f'outputs/{RULE}/{d}","X775 / f'outputs/{d}");p.write_text(t)
