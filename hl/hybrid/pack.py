"""Select by smoothed development F1. Never read validation images here."""
import json,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:3])
modes=['coarse','local','hybrid','rescue']
trials={}; selected={}; rank={}
for mode in modes:
    keys=[mode,mode+'-aug']
    for key in keys:
        trials[key]=json.loads((src/(key+'.dev')).read_text())
    selected[mode]=key=max(keys,key=lambda k:trials[k]['best']['smooth'])
    rank[mode]=json.loads((src/(key+'.model')).read_text())
rank['defaultMode']=max(modes[1:],key=lambda m:trials[selected[m]]['best']['smooth'])
(dst/'results').mkdir(parents=True,exist_ok=True)
(dst/'rank.json').write_text(json.dumps(rank,separators=(',',':'))+'\n')
(dst/'results'/'search.json').write_text(json.dumps(dict(selected=selected,defaultMode=rank['defaultMode'],trials=trials),indent=2)+'\n')
print(selected,rank['defaultMode'])
