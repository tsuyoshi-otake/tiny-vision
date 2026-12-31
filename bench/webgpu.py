"""Shibuya video and photos, Chromium / WebGPU. Run with python bench/webgpu.py.

Uses the standalone JS and weights unchanged. Frames and code are served only
on loopback. Reported times include awaiting each prediction, exclude decode,
I/O and warm-up. Use --light to disable the crowd pass. If Chromium has no
hardware adapter, --swiftshader enables software execution for accuracy tests.
Use --photos for the three demo photos with the same 1080 px cap as the app.
For a short four-mode test, add --max-edge 320 --photo-mode all --photo-key qfront.
This software timing does not measure performance on a physical GPU.
"""
import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from threading import Thread

from playwright.sync_api import Error as BrowserError, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
W, H = 512, 288
FLAGS = ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-angle=swiftshader']
PAGE = b'<!doctype html><title>VideoGPU test</title><link rel="icon" href="data:,"><script src="/engine.js"></script>'

# Count real GPU submissions so a silent CPU fallback cannot pass the comparison.
START = """async ({cpuOnly, frames, crowds, swiftshader, photos, edge}) => {
 const weights = new Uint8Array(await (await fetch('/model.bin')).arrayBuffer())
 const tv=new TinyVision(weights)
 const info={simd:!!tv.person.net.wasm,submissions:0,errors:[],adapters:[]}
 const inputs=[]
 if (photos) {
  // Match demo/app.js: draw once, then give both detectors the same RGBA.
  const canvas=document.createElement('canvas'), ctx=canvas.getContext('2d',{willReadFrequently:true})
  const images=new Map()
  info.photos=[]
  info.options={}
  for (const {key,mode} of photos) {
   if (!images.has(key)) {
    const image=await createImageBitmap(await (await fetch('/'+key+'.webp')).blob())
    const k=Math.min(1,edge/Math.max(image.width,image.height))
    const w=canvas.width=Math.max(1,Math.round(image.width*k))
    const h=canvas.height=Math.max(1,Math.round(image.height*k))
    ctx.drawImage(image,0,0,w,h)
    image.close()
    const pixels=ctx.getImageData(0,0,w,h).data
    const hash=await crypto.subtle.digest('SHA-256',pixels)
    const sha256=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('')
    images.set(key,{w,h,pixels})
    info.photos.push({key,w,h,sha256})
   }
   const opts={fast:false,extended:mode!=='basic',verify:mode==='support'?'support':mode!=='off',
               threshold:.7,time:null}
   info.options[mode]=opts
   inputs.push({...images.get(key),opts})
  }
 } else {
  const pixels=new Uint8Array(await (await fetch('/rgba')).arrayBuffer())
  const w=512,h=288,n=w*h*4
  info.opts={fast:true,crowds,threshold:.7,time:null}
  for (let i=0;i<frames.length;i++)inputs.push({w,h,pixels:pixels.subarray(i*n,(i+1)*n),opts:info.opts})
 }
 let detector
 if (!cpuOnly) {
  if (!navigator.gpu) throw Error('WebGPU unavailable')
  if (typeof TinyVision.VideoGPU!=='function') throw Error('Missing VideoGPU export')
  const submit=GPUQueue.prototype.submit, device=GPUAdapter.prototype.requestDevice
  GPUQueue.prototype.submit=function(...args){
   ++info.submissions
   return submit.apply(this,args)
  }
  GPUAdapter.prototype.requestDevice=async function(...args){
   const a=this.info
   info.adapters.push({vendor:a.vendor,architecture:a.architecture,description:a.description,fallback:a.isFallbackAdapter})
   if (!swiftshader && (a.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(a.architecture+' '+a.description)))
    throw Error('Software adapter requires --swiftshader')
   const d=await device.apply(this,args)
   d.addEventListener('uncapturederror',e=>info.errors.push(e.error.message))
   return d
  }
  detector=new TinyVision.VideoGPU(tv,{allowSoftware:swiftshader})
 }
 window.bench=async (i,gpu)=>{
  const {pixels,w,h,opts}=inputs[i]
  const p=pixels.slice(), at=info.submissions, t=performance.now()
  let boxes
  if (!gpu) boxes=tv.run(p,w,h,opts)
  else if (photos) boxes=await detector.photo(p,w,h,opts)
  else boxes=await detector.run(p,w,h,opts)
  const ms=performance.now()-t
  if (!Array.isArray(boxes)) throw Error('Expected an array of predictions')
  for (const {x,y,w,h,score,label} of boxes) {
   if (label!=='person'||![x,y,w,h,score].every(Number.isFinite)||w<=0||h<=0||score<opts.threshold)
    throw Error('Invalid detection')
  }
  if (gpu!==(info.submissions>at)) throw Error('Unexpected submission count, GPU='+gpu)
  return {frame:frames[i],boxes,ms,submissions:info.submissions-at}
 }
 window.finishTest=()=>{detector?.destroy();return info}
 return info
}"""


@contextmanager
def serve(assets):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in assets:
                self.send_error(404)
                return
            mime, body = assets[self.path]
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://localhost:{server.server_port}/'
        finally:
            server.shutdown()
            thread.join()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(root, corpus, frames):
    folder = root / 'samples/shibuya'
    files = ['init.mp4', *(f'view{i:02}.m4s' for i in range(11))]
    stream = b''.join((folder / f).read_bytes() for f in files)
    assert sha(stream) == corpus['video_sha256']
    select = '+'.join(f'eq(n\\,{f})' for f in frames)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
               '-i', 'pipe:0', '-vf', f'select={select},scale={W}:{H}:flags=bilinear,format=rgba',
               '-frames:v', str(len(frames)), '-fps_mode', 'passthrough', '-f', 'rawvideo',
               '-threads', '1', 'pipe:1']
    rgba = subprocess.check_output(command, input=stream)
    assert len(rgba) == W*H*4*len(frames)
    return rgba


def iou(a, b):
    def axis(u, v):
        return max(0, min(a[u]+a[v], b[u]+b[v])-max(a[u], b[u]))

    common = axis('x', 'w') * axis('y', 'h')
    return common / (a['w']*a['h'] + b['w']*b['h'] - common)


def matches(cpu, gpu, threshold):
    """Maximum one-to-one matching at the requested IoU, regardless of box order."""
    edges = [sorted((j for j, b in enumerate(gpu) if iou(a, b) >= threshold),
                    key=lambda j: -iou(a, gpu[j])) for a in cpu]
    owner = {}

    def add(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or add(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(cpu)):
        add(i, set())
    return [(cpu[i], gpu[j]) for j, i in owner.items()]


def summarize(rows):
    summary = {}
    for key in ('cpu', 'gpu'):
        if key not in rows[0]:
            return summary
        ms = sorted(t for r in rows for t in r[key]['ms'])
        summary[key] = dict(boxes=sum(len(r[key]['boxes']) for r in rows),
                            median_ms=median(ms), p95_ms=ms[math.ceil(.95*len(ms))-1])
    boxes = [(r['cpu']['boxes'], r['gpu']['boxes']) for r in rows]
    pairs = [p for a, b in boxes for p in matches(a, b, .5)]

    def delta(keys):
        return max((abs(a[k]-b[k]) for a, b in pairs for k in keys), default=None)

    summary.update(exact_frames=sum(a == b for a, b in boxes), frames=len(rows),
                   matched50=len(pairs), matched99=sum(len(matches(a, b, .99)) for a, b in boxes),
                   max_box_delta=delta(('x', 'y', 'w', 'h')), max_score_delta=delta(('score',)),
                   min_iou=min((iou(a, b) for a, b in pairs), default=None))
    return summary


def compare(browser, url, args, frames, photos):
    page = browser.new_page()
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('console', lambda m: print(m.type, m.text, file=sys.stderr)
            if m.type in ('warning', 'error') else None)
    page.goto(url)
    page.evaluate(START, dict(cpuOnly=args.cpu_only, frames=frames,
                              crowds=not args.light, swiftshader=args.swiftshader,
                              photos=photos, edge=args.max_edge))

    def run(i, key):
        return page.evaluate('([i,gpu])=>bench(i,gpu)', [i, key == 'gpu'])

    kinds = ['cpu'] if args.cpu_only else ['cpu', 'gpu']
    cold = {k: run(0, k)['ms'] for k in kinds}
    rows = [dict(frame=f) for f in frames]
    for trial in range(args.repeat):
        for i, row in enumerate(rows):
            for key in (kinds if (trial+i) % 2 == 0 else reversed(kinds)):
                sample = run(i, key)
                assert sample['frame'] == row['frame']
                if trial == 0:
                    row[key] = dict(boxes=sample['boxes'], ms=[], submissions=[])
                assert sample['boxes'] == row[key]['boxes'], (key, frames[i], 'non-deterministic output')
                for field in ('ms', 'submissions'):
                    row[key][field].append(sample[field])
    runtime = page.evaluate('finishTest()')
    errors.extend(runtime['errors'])
    if errors:
        raise RuntimeError(errors)
    result = dict(chromium=browser.version, cold_ms=cold, runtime=runtime, rows=rows,
                  summary=summarize(rows))
    if photos:
        modes = dict.fromkeys(item['mode'] for item in photos)
        result['by_mode'] = {m: summarize([r for r, item in zip(rows, photos) if item['mode'] == m])
                             for m in modes}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--chromium', default=shutil.which('chromium'))
    cli.add_argument('--swiftshader', action='store_true',
                     help='Allow a software adapter for local correctness checks')
    cli.add_argument('--cpu-only', action='store_true', help='Collect a CPU baseline without WebGPU')
    cli.add_argument('--light', action='store_true', help='Skip the extra crowd scan')
    cli.add_argument('--photos', action='store_true', help='Compare still image detection on the demo photos')
    cli.add_argument('--max-edge', type=int, help='Photo size limit (default: 1080 px)')
    cli.add_argument('--photo-key', choices=('qfront', 'station', 'rain'), help='Select one demo photo')
    cli.add_argument('--photo-mode', choices=('standard', 'support', 'off', 'basic', 'all'),
                     help='Photo verification (off skips verification, basic skips all extended detection)')
    cli.add_argument('--frames',
                     help='Comma-separated indices, or "annotated" for the 21 demo frames')
    cli.add_argument('--repeat', default=2, type=int)
    args = cli.parse_args()
    if args.repeat < 1:
        cli.error('Use a positive repeat count.')
    root = args.root
    js = (root / 'release/tiny-vision-5k-v25.3.js').read_bytes()
    weights = (root / 'release/vision-5k-v25.bin').read_bytes()
    assets = {'/': ('text/html', PAGE), '/engine.js': ('text/javascript', js),
              '/model.bin': ('application/octet-stream', weights)}
    photos = None
    if args.photos:
        if args.light or args.frames is not None:
            cli.error('--light and --frames apply to video only.')
        if args.max_edge is None:
            args.max_edge = 1080
        if not 1 <= args.max_edge <= 1080:
            cli.error('--max-edge must be between 1 and 1080.')
        manifest = json.loads((root / 'samples/manifest.json').read_text())
        keys = [r['key'] for r in manifest if not r.get('video')]
        if args.photo_key:
            keys = [args.photo_key]
        modes = ('standard', 'support', 'off', 'basic') if args.photo_mode == 'all' else [args.photo_mode or 'standard']
        photos = [dict(key=key, mode=mode) for mode in modes for key in keys]
        frames = [item['key'] + '/' + item['mode'] for item in photos]
        for key in keys:
            name = key + '.webp'
            assets['/' + name] = ('image/webp', (root / 'samples' / name).read_bytes())
        inputs = dict(max_edge=args.max_edge, photos=photos,
                      photo_sha256={key: sha(assets['/' + key + '.webp'][1]) for key in keys})
    else:
        if args.photo_mode or args.photo_key or args.max_edge is not None:
            cli.error('Use --photos with --photo-mode, --photo-key or --max-edge.')
        corpus = json.loads((root / 'corpus/shibuya.json').read_text())
        frames = ([r['frame'] for r in corpus['items'] if isinstance(r.get('frame'), int)]
                  if args.frames == 'annotated' else list(map(int, (args.frames or '0,4,8,12').split(','))))
        if not frames or frames != sorted(set(frames)) or frames[0] < 0:
            cli.error('Use increasing non-negative frame numbers.')
        rgba = decode(root, corpus, frames)
        assets['/rgba'] = ('application/octet-stream', rgba)
        inputs = dict(video_sha256=corpus['video_sha256'], decoded_sha256=sha(rgba))
    flags = FLAGS if args.swiftshader else []
    with serve(assets) as url, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium, headless=True, args=flags)
        try:
            result = compare(browser, url, args, frames, photos)
        except BrowserError as err:
            if not args.cpu_only and any(key in str(err).lower() for key in
                                         ('unavailable', 'adapter', 'software', 'not supported')):
                raise SystemExit(f'{err}\nNo usable WebGPU adapter. Use --cpu-only for a baseline '
                                 'or --swiftshader with a compatible Chromium for software testing.') from None
            raise
        finally:
            browser.close()
    result.update(js_sha256=sha(js), weights_sha256=sha(weights), frames=frames,
                  repeat=args.repeat, flags=flags, **inputs)
    print(json.dumps(result, allow_nan=False))
    print(json.dumps(result['summary']), file=sys.stderr)


if __name__ == '__main__':
    main()
