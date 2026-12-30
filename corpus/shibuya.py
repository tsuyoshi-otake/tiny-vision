"""Export the manually marked Shibuya demo keyframes as a training-only set."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'samples'


def read_labels():
    data = json.loads((HERE / 'shibuya.json').read_text())
    assert data['fps'] == 25
    photos, frames = set(), []
    for item in data['items']:
        w, h = item['size']
        if 'frame' in item:
            assert 0 <= item['frame'] < 1650 and [w, h] == [896, 504]
            frames.append(item['frame'])
        else:
            photos.add(item['photo'])
        boxes = item['boxes']
        for group in ('boxes', 'ignore'):
            for x, y, right, bottom, *tags in item[group]:
                assert 0 <= x < right <= w and 0 <= y < bottom <= h
                if group == 'boxes':
                    assert bottom-y >= 32
                    assert set(tags) <= {'edge', 'occluded', 'seated'}
                    assert ('edge' in tags) == (x == 0 or y == 0 or right == w or bottom == h)
        for a, b in item['pairs'] + item.get('wrist_overlap', []):
            assert 1 <= a < b <= len(boxes)
    assert photos == {'qfront.webp', 'station.webp', 'rain.webp'}
    assert frames == sorted(set(frames)) and len(frames) == 21
    assert len(data['items']) == 24
    for name in photos:
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest() == data['photos'][name]
    return data, frames


def decode(data, frames, out):
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder)/'sample.mp4'
        sha = hashlib.sha256()
        with video.open('wb') as f:
            for name in ['init.mp4', *(f'view{i:02d}.m4s' for i in range(11))]:
                chunk = (SRC/'shibuya'/name).read_bytes()
                sha.update(chunk)
                f.write(chunk)
        if sha.hexdigest() != data['video_sha256']:
            raise ValueError('Video has changed')
        select = '+'.join(f'eq(n\\,{frame})' for frame in frames)
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf',
                        f'select={select},scale=896:504', '-fps_mode', 'vfr',
                        '-q:v', '2', str(Path(folder)/'%03d.jpg')], check=True)
        for i, frame in enumerate(frames, 1):
            shutil.copyfile(Path(folder)/f'{i:03d}.jpg', out/f'frame{frame:04d}.jpg')


def reflect(item):
    w = item['size'][0]
    return {**item, **{
        name: [[w-r, y, w-x, b, *tags] for x, y, r, b, *tags in item[name]]
        for name in ('boxes', 'ignore')
    }}


def export(data, out, flip):
    names = []
    for row in data['items']:
        if 'frame' in row:
            names.append('frame%04d.jpg' % row['frame'])
        else:
            names.append(row['photo'])
            shutil.copyfile(SRC/names[-1], out/'images/train'/names[-1])
    if flip:
        subprocess.run(['node', str(HERE/'mirror.cjs'), str(out/'images/train'), *names], check=True)
    images, boxes, ignored, wrists, holding = [], [], [], [], []
    count = len(names)
    for i in range(count*(2 if flip else 1)):
        source = i % count
        row = data['items'][source]
        w, h = row['size']
        name = names[source]
        if i >= count:
            name = Path(name).stem+'-flip.png'
            row = reflect(row)
            assert reflect(row) == data['items'][source]
        key = i+1
        image = dict(id=key, file_name='images/train/'+name, width=w, height=h,
                     original_id=source+1, flipped=i >= count)
        if 'frame' in row:
            image.update(frame=row['frame'], seconds=row['frame']/data['fps'])
        images.append(image)
        first = len(boxes)
        lines = []
        for x, y, r, b, *tags in row['boxes']:
            a, d = r-x, b-y
            boxes.append(dict(id=len(boxes)+1, image_id=key, category_id=1,
                              bbox=[x, y, a, d], area=a*d, iscrowd=0, attributes=tags))
            lines.append(f'0 {(x+r)/(2*w):.8f} {(y+b)/(2*h):.8f} {a/w:.8f} {d/h:.8f}\n')
        (out/'labels/train'/Path(name).with_suffix('.txt')).write_text(''.join(lines))
        for x, y, r, b in row['ignore']:
            ignored.append(dict(image_id=key, bbox=[x, y, r-x, b-y]))
        for attr, pairs in [('pairs', holding), ('wrist_overlap', wrists)]:
            for i, j in row.get(attr, []):
                pairs.append([first+i, first+j])
    labels = dict(images=images, annotations=boxes, categories=[dict(id=1, name='person')],
                  ignore_regions=ignored, holding_hands=holding, wrist_overlap=wrists)
    (out/'instances_train.json').write_text(json.dumps(labels, separators=(',', ':'))+'\n')
    (out/'classes.txt').write_text('person\n')
    shutil.copyfile(SRC/'CREDITS.md', out/'CREDITS.md')
    shutil.copyfile(HERE/'SHIBUYA.md', out/'README.md')
    html = (HERE/'shibuya.html').read_text()
    (out/'index.html').write_text(html.replace('/* DATA */', json.dumps(labels, ensure_ascii=False)))
    print(len(images), 'images,', len(boxes), 'boxes,', len(ignored), 'ignore regions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--flip', action='store_true', help='also export horizontal reflections')
    args = parser.parse_args()
    data, frames = read_labels()
    for name in ('images/train', 'labels/train'):
        (args.destination/name).mkdir(parents=True, exist_ok=True)
    decode(data, frames, args.destination/'images/train')
    export(data, args.destination, args.flip)
