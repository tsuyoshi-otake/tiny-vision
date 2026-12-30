"""Verify the training export against the original, unmirrored annotations."""
import argparse
import json
from pathlib import Path


def check(folder):
    raw = Path(__file__).resolve().parents[1]/'corpus/shibuya.json'
    source = json.loads(raw.read_text())['items']
    data = json.loads((folder/'instances_train.json').read_text())
    images = data['images']
    assert len(images) in (24, 48) and len(source) == 24
    assert data['categories'] == [dict(id=1, name='person')]
    assert (folder/'classes.txt').read_text().splitlines() == ['person']
    assert (folder/'index.html').is_file()
    ids = 0
    ignored = 0
    pairs = {'wrist_overlap': [], 'holding_hands': []}
    for i, image in enumerate(images):
        original = source[i % 24]
        w, h = original['size']
        flip = i >= 24
        assert image['id'] == i+1 and image['original_id'] == i % 24 + 1
        assert image['flipped'] is flip and [image['width'], image['height']] == [w, h]
        frame = original.get('frame')
        assert image.get('frame') == frame
        if frame is not None:
            assert image['seconds'] == frame/25
        name = original['photo'] if frame is None else f'frame{frame:04d}.jpg'
        if flip:
            name = Path(name).stem+'-flip.png'
        assert image['file_name'] == 'images/train/'+name
        assert (folder/image['file_name']).stat().st_size > 0
        text = (folder/'labels/train'/Path(name).with_suffix('.txt')).read_text()
        for key, group in [('wrist_overlap', 'wrist_overlap'), ('holding_hands', 'pairs')]:
            for a, b in original.get(group, []):
                pairs[key].append([ids+a, ids+b])
        for box, line in zip(original['boxes'], text.splitlines(), strict=True):
            x, y, r, b, *tags = box
            left = w-r if flip else x
            a = data['annotations'][ids]
            ids += 1
            assert a['id'] == ids and a['image_id'] == i+1 and a['category_id'] == 1
            assert a['attributes'] == tags and a['iscrowd'] == 0 and a['area'] == (r-x)*(b-y)
            assert a['bbox'] == [left, y, r-x, b-y]
            cls, cx, cy, bw, bh = map(float, line.split())
            assert cls == 0 and bw > 0 and bh > 0
            pixels = [(cx-bw/2)*w, (cy-bh/2)*h, bw*w, bh*h]
            assert max(abs(t-u) for t, u in zip(pixels, a['bbox'])) < 1e-5
        for x, y, r, b in original['ignore']:
            region = data['ignore_regions'][ignored]
            ignored += 1
            assert region == dict(image_id=i+1, bbox=[w-r if flip else x, y, r-x, b-y])
    for key in pairs:
        assert data[key] == pairs[key]
    assert ids == len(data['annotations']) == 566 * (len(images)//24)
    assert ignored == len(data['ignore_regions']) == 149 * (len(images)//24)
    print('Verified', len(images), 'images,', ids, 'person boxes,', ignored, 'ignore regions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so all checks execute')
    check(args.folder)
