"""Freeze and verify additional COCO val2017 images. Never runs inference."""
import argparse, csv, io, json, struct, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

from selection import select, sha

HERE = Path(__file__).resolve().parent
ANN_URL = 'https://huggingface.co/datasets/merve/coco/resolve/main/annotations/person_keypoints_val2017.json'
HOSTS = ['https://s3.amazonaws.com/images.cocodataset.org', 'https://images.cocodataset.org']


def download(url):
    cmd = ['curl', '-fsSL', '--connect-timeout', '8', '--max-time', '90',
           '--max-filesize', '16000000', url]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode:
        raise ValueError(f'{url}: {p.stderr[:100]}')
    return p.stdout


def digest(raw, size=None):
    with Image.open(io.BytesIO(raw)) as img:
        if img.format != 'JPEG':
            raise ValueError('Expected a JPEG')
        if size is not None and img.size != size:
            raise ValueError('Unexpected image size')
        rgb = img.convert('RGB').tobytes()
        return sha(raw), sha(struct.pack('>II', *img.size) + rgb), sha(rgb)


def fetch(x, directory, expected):
    name = x['file_name']
    dest = directory/name
    size = x['width'], x['height']
    if dest.is_file():
        return digest(dest.read_bytes(), size)
    errors = []
    for host in HOSTS * 2:
        try:
            raw = download(host + '/val2017/' + name)
            result = digest(raw, size)
            if expected and expected[x['id']] != result[0]:
                raise ValueError('JPEG digest does not match frozen manifest')
            tmp = dest.with_suffix('.tmp')
            tmp.write_bytes(raw)
            tmp.replace(dest)
            return result
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError((name, errors))


def freeze(path, content):
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'{path} differs from frozen reference')
    if not path.exists():
        path.write_bytes(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=HERE.parent/'repo')
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('-j', type=int, default=10)
    args = p.parse_args()
    out = args.out
    data = out/'data'
    data.mkdir(parents=True, exist_ok=True)
    ann = out/'keypoints.json'
    if not ann.exists():
        ann.write_bytes(download(ANN_URL))
    imgs, labels = select(ann, args.repo)
    ids = ''.join(str(x['id'])+'\n' for x in imgs).encode()
    if sha(ids) != '7f94392b0b5cd1163df9069bfbf7aba08012d05d9df2ebea5b8e95f666ee08a2':
        raise ValueError('Holdout IDs differ from frozen reference')
    freeze(out/'ids.txt', ids)
    packed = (json.dumps(labels, separators=(',', ':'))+'\n').encode()
    if sha(packed) != 'd00013ca1c36b7f81f6b9d53fec670a7c0e3ad93d7a9f8ed57c27f711f5226ce':
        raise ValueError('Holdout annotations differ from frozen reference')
    freeze(out/'labels.json', packed)
    expected = {}
    if (HERE/'fresh.csv').is_file():
        with (HERE/'fresh.csv').open() as f:
            expected = {int(r['image_id']): r['sha256'] for r in csv.DictReader(f)}
    hashes = {}
    with ThreadPoolExecutor(args.j) as pool:
        futures = {pool.submit(fetch, x, data, expected): x['id'] for x in imgs}
        for future in as_completed(futures):
            hashes[futures[future]] = future.result()
            if len(hashes) % 20 == 0:
                print('verified', len(hashes), flush=True)
    assert len(hashes) == 200
    for idx in range(3):
        assert len({row[idx] for row in hashes.values()}) == 200
    out_csv = io.StringIO()
    writer = csv.writer(out_csv, lineterminator='\n')
    writer.writerow(['image_id','sha256','n_instances','n_ignore','license_id','url','flickr','rgb_sha256','pixels_sha256'])
    for x, y in zip(imgs, labels):
        jpeg, rgb, pixels = hashes[x['id']]
        writer.writerow([x['id'], jpeg, len(y['gt']), len(y['ignore']), x['license'],
                         x['coco_url'], x['flickr_url'], rgb, pixels])
    if expected and {i: t[0] for i, t in hashes.items()} != expected:
        raise ValueError('JPEG digest mismatch')
    manifest = out_csv.getvalue().encode()
    if sha(manifest) != 'df90561e3be8c9516671cd4aba232d684f13e5496fd7f19c46db5287c2a3fa31':
        raise ValueError('Manifest differs, check image and JPEG decoder versions')
    freeze(out/'fresh.csv', manifest)


if __name__ == '__main__':
    main()
