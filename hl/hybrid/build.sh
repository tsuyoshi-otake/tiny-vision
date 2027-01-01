#!/bin/sh
# Reuse the same HOG, overflow-generated splits and edge regressors as round 3.
set -eu
cd "$(dirname "$0")"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
mkdir "$temp/wide"
cp ../hl.ld "$temp/"
cp ../wide/*.h ../wide/detect.c ../wide/build.sh "$temp/wide/"
mkdir "$temp/round2"
cp ../round2/rules.h "$temp/round2/"
python3 - "$temp/wide" <<'PY'
import pathlib, sys
p=pathlib.Path(sys.argv[1])
data=pathlib.Path('../wide/model.bin').read_bytes()
assert len(data)==2048+61*1344
# First forest (320 trees) and all four groups of 48 edge regressors.
(p/'model.bin').write_bytes(data[:2048+61*320]+data[-61*192:])
cfg=dict(NT=320,TOTAL=512,MODELS=1,GATE=191000,EARLY=-54,
         SMALL=0,CUTOFF=-113000,NMS=41,BIAS=-36)
lines=[]
for line in (p/'config.h').read_text().splitlines():
    key=line.split()[1]
    lines.append(f'#define {key} ({cfg.pop(key)})' if key in cfg else line)
assert not cfg
(p/'config.h').write_text('\n'.join(lines)+'\n')
PY
sh "$temp/wide/build.sh"
cp "$temp/wide/person" propose
chmod 755 propose
