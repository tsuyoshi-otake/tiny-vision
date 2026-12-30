from split import ROOT
import json

def order():
    pool = json.loads((ROOT / 'pool-long.json').read_text())

    def rank(group):
        return sorted([o for o in group if o['license'] in (4, 5, 7, 8)], key=lambda o: (-int(o['license'] == 4), -(sum((g['h'] for g in o['gt'])) / len(o['gt'])) ** 0.7 * len(o['gt']) ** 0.3, o['id']))
    return rank(pool[:2500]) + rank(pool[2500:])
