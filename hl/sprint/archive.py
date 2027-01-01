"""Freeze or verify the measurement records without downloading COCO again."""
from argparse import ArgumentParser, Namespace
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from report import main as report, HERE, load

RESULTS = HERE/'results'
NATIVE_SHA = '8309268f0eb1b68981c1871d8d7c5ceb64d0aaa5749c0a5ce922f7046d03e0c9'


def files(backend):
    path = 'native' if backend=='avx2' else backend
    for i in range(540):
        yield Path('check-'+path+'-1')/f'{i}-v264.json'
    if backend == 'native':
        for t in [1, 8]:
            for j in range(0,90,10):
                for name in ['v262','v263','v264']:
                    yield Path(f'time-native-{t}')/f'{j}-{name}.json'


def verify(backend, source):
    archive = RESULTS/(backend+'.jsonl.gz')
    if source:
        lines = [(source/name).read_bytes() for name in files(backend)]
        archive.write_bytes(gzip.compress(b''.join(lines),compresslevel=9,mtime=0))
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        lines = gzip.decompress(archive.read_bytes()).splitlines()
        for name, line in zip(files(backend), lines, strict=True):
            (tmp/name).parent.mkdir(exist_ok=True)
            (tmp/name).write_bytes(line+b'\n')
        dest = tmp/'report'
        report(Namespace(source=tmp, dest=dest, check_threads=1,
                         backend='wasm' if backend=='wasm' else 'native',
                         archived_addon=NATIVE_SHA, timings=[1,8] if backend=='native' else []))
        for p in dest.iterdir():
            target=RESULTS/(backend+'-'+p.name if p.name=='summary.json' else p.name)
            if source and (p.suffix!='.csv' or backend=='native'):
                target.write_bytes(p.read_bytes())
            assert target.read_bytes()==p.read_bytes(), p.name
        print(backend, len(lines), 'verified')


if __name__ == '__main__':
    parser=ArgumentParser()
    parser.add_argument('--freeze', type=Path, nargs=2, metavar=('PRIMARY','AVX2'),
                        help='source directories of the standard and forced AVX2 runs')
    args=parser.parse_args()
    paths=['native','wasm','avx2']
    for backend in paths:
        verify(backend, args.freeze[backend=='avx2'] if args.freeze else None)
    a,b,c=[load(RESULTS/(k+'-summary.json')) for k in paths]
    assert a['results']==b['results']==c['results']
    assert a['identical']==b['identical']==c['identical']==540
    print('Three CPU paths agree on 540 photos.')

