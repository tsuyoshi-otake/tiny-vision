"""Check image order and report 30-image timings up to full-size foreground union."""
import csv,json,numpy as np
from pathlib import Path
data = Path('results')
keys = [img['key'] for img in json.loads((data/'val8-boxes.json').read_text())[:30]]
with (data/'times.csv').open('w') as output:
    rows=csv.writer(output)
    rows.writerow(['variant','sample','warmup','images','median_ms','p95_ms'])
    for n in ['v7-full','v8-full','yolo11-timing']:
        obj=json.loads((data/(n+'.json')).read_text())
        assert keys==[r['key'] for r in obj['rows']] and len(keys)==30 and obj['metrics']['warmup']==3
        times=np.percentile([r['ms'] for r in obj['rows']],[50,95])
        np.testing.assert_allclose(times,[obj['metrics'][k] for k in ('median_ms','p95_ms')])
        rows.writerow([n.split('-')[0],'val8',3,len(keys),*times.round(2)])
