"""Availability qualification; preserves original numerical outputs. No GPU or new probes."""
import pathlib,json,numpy as np
E=pathlib.Path(__file__).resolve().parents[1];O=E/'outputs'
g=np.load(O/'gradients.npz');d=np.load(O/'directions.npz');raw=json.loads((O/'finite_difference.json').read_text())
pointzero=not np.any(d['batch_points'][0]);assert pointzero
q=dict(original_joint_split_available=raw['joint']['valid'],original_point_numeric_check=raw['points']['valid'],original_point_direction_zero=pointzero,point_directional_evidence_available=False,reason='Prescribed first-batch point direction is identically zero. Its central difference is a zero-information identity, not validation. Full-batch point direction is nonzero but has no dedicated finite-difference validation in the sealed probe set.',realized_loss_labels_unchanged=True,all_curvature_splits_available=False)
(O/'availability.json').write_text(json.dumps(q,indent=2))
