"""Read-only acceptance check: python verify_smoke.py RUN_ROOT STDOUT_LOG."""
import json
import math
from pathlib import Path
import re
import sys

root, log_path = map(Path, sys.argv[1:])

def read(name):
    return json.loads((root / 'evidence' / name).read_text())

reset = read('grpo-reset-groups.json')
rows = reset['records']
assert reset['group_size'] == len(rows) == 8
assert [x['slot'] for x in rows] == list(range(8))
assert len({(x['reset_id'], x['task'], x['trial']) for x in rows}) == 1
scores = read('grpo-group-rewards.json')
assert len(scores['group_scores']) == 1
assert len(scores['group_scores'][0]) == 8 and len(set(scores['group_scores'][0])) > 1
assert all(map(math.isfinite, scores['group_scores'][0]))
assert 0 < read('grpo-advantages.json')['nonzero_advantage_positions'] <= scores['valid_chunk_positions']
u = read('grpo-update.json')
assert all(step == 0 for step in u['optimizer_steps_before'])
assert u['optimizer_steps_after'] == [1] and u['before'] != u['after'] and not u['value_head']
assert math.isfinite(u['grad_norm']) and u['grad_norm'] > 0
assert read('actor-to-phyai-version-1.json') == {'global_step': 1, 'sync_returned': True}
log = log_path.read_text(errors='replace')
loads = re.findall(r'hot weight update applied: version=(\d+), loaded=(\d+)', log)
assert [v for v, _ in loads] == ['0', '1'] and all(int(n) > 0 for _, n in loads)
assert log.count('Saving checkpoint at step 1.') == 1
chk = list((root / 'training').glob('*/checkpoints/global_step_1/actor/dcp_checkpoint'))
assert len(chk) == 1 and not list((root / 'training').rglob('full_weights.pt'))
payload = list(chk[0].glob('*.distcp'))
assert payload and all(p.stat().st_size > 0 for p in [chk[0] / '.metadata', *payload])
print(json.dumps({'optimizer_updates': 1, 'group_rewards': scores['group_scores'][0], 'gradient_norm': u['grad_norm'], 'phyai_hot_load': loads, 'dcp': str(chk[0]), 'independent_restore': 'not checked'}, indent=2))
