"""Measure overlay updates separately from video and inference in Chromium."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
import argparse
import hashlib
import json

from playwright.sync_api import sync_playwright


class Local(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def copyfile(self, *args):
        try:
            super().copyfile(*args)
        except (ConnectionResetError, BrokenPipeError):
            pass


INIT="""
(() => {
 const get = id => document.getElementById(id)
 let active = null, warmup = 0, t0, t1, lastStroke=null
 const now=()=>performance.now()
 const playing=()=>active && !active.v.paused && !active.v.ended && !active.v.seeking && now()<=t1
 const offset=()=>now()-t0
 const original=Worker.prototype.postMessage, picked=new WeakSet()
 Worker.prototype.postMessage=function(message,...args){
  if(!picked.has(this)){
    picked.add(this)
    this.addEventListener('message',e=>{
      const isResult=Array.isArray(e.data?.boxes)
      if(isResult)warmup++
      if(playing()){
        if(isResult)active.workers.push([offset(),e.data.boxes.length,e.data.ms||null])
        else active.unknown.push([offset(),Object.keys(e.data||{})])
      }
    })
  }
  if(playing())active.sent.push([offset(),Object.keys(message||{}),message?.opts?.fast])
  return original.call(this,message,...args)
 }
 const ctx=CanvasRenderingContext2D.prototype,stroke=ctx.strokeRect
 ctx.strokeRect=function(x,y,w,h){
   if(this.canvas.id==='marked'&&playing()){
     if(!lastStroke){
       lastStroke=[offset()]
       const a=active, capture=lastStroke
       queueMicrotask(()=>{
         a.draws.push(capture)
         if(lastStroke===capture)lastStroke=null
       })
     }
     lastStroke.push(x,y,w,h)
   }
   return stroke.apply(this,arguments)
 }
 window.benchReady=()=>warmup
 window.benchRun=async (duration,controls)=>{
   const v=document.querySelector('video')
   const data={raf:[],video:[],draws:[],workers:[],sent:[],unknown:[],inputs:[],waits:[],duration}
   let resolve
   const done=new Promise(r=>resolve=r)
   const quality=()=>{const f=v.getVideoPlaybackQuality();return [v.currentTime,f.totalVideoFrames,f.droppedVideoFrames]}
   const onWait=e=>{if(playing())data.waits.push([offset(),e.type])}
   v.addEventListener('waiting',onWait)
   v.addEventListener('stalled',onWait)
   const onFrame=(ts,meta)=>{
     if(!active)return
     if(playing())data.video.push([offset(),meta.mediaTime,meta.presentedFrames])
     if(now()<=t1)v.requestVideoFrameCallback(onFrame)
   }
   function tick(){
     if(now()>=t1){
       data.actual=offset()
       active=null
       data.end=quality()
       v.removeEventListener('waiting',onWait)
       v.removeEventListener('stalled',onWait)
       resolve(data)
       return
     }
     if(playing())data.raf.push(offset())
     requestAnimationFrame(tick)
   }
   t0=now();t1=t0+duration
   data.start=quality()
   active={...data,v}
   requestAnimationFrame(tick);v.requestVideoFrameCallback(onFrame)
   const events=[[1200,'threshold',.65],[2350,'threshold',.70],[3800,'threshold',.75],[3880,'threshold',.8],[3960,'threshold',.85],[4040,'threshold',.9],[5900,'restore']]
   if(controls)for(const [at,key,value] of events)setTimeout(()=>{
     if(!playing())return
     const st=offset()
     if(value!==undefined){
       get(key).value=value;get(key).dispatchEvent(new Event('input',{bubbles:true}))
     }else get(key).click()
     data.inputs.push([st,key,value??null,offset()-st,st-at])
   },at)
   return done
 }
})()
"""
def summary(data):
    ms=data['duration']
    def timing(times):
        gaps=[b-a for a,b in zip([0]+times,times+[ms])]
        return dict(n=len(times),hz=round(1000*len(times)/ms,2),
                    max_ms=round(max(gaps),1),
                    p95_ms=round(sorted(gaps)[max(0,int(.95*len(gaps))-1)],1),
                    over100=sum(v>100 for v in gaps),over250=sum(v>250 for v in gaps))
    def changes(rows,prec):
        last=None
        for row in rows:
            position=tuple(round(v,prec) for v in row[1:])
            if position!=last:
                yield row[0]
            last=position
    rows=data['draws']
    start,end=data['start'],data['end']
    return dict(raf=timing(data['raf']),video=timing([v[0] for v in data['video']]),draws=timing([v[0] for v in rows]),
                changes=timing(list(changes(rows,2))),whole_pixel_changes=timing(list(changes(rows,0))),
                workers=timing([v[0] for v in data['workers']]),sent=len(data['sent']),
                total_frames=end[1]-start[1],dropped=end[2]-start[2],play_time=round(end[0]-start[0],3),
                duration=ms,actual_ms=round(data['actual'],1),inputs=[(v[1],round(v[3],1),round(v[4],1)) for v in data['inputs']],
                waits=data['waits'],unknown=data['unknown'][:2])


def benchmark(folder, controls, chromium):
    digest = hashlib.sha256((folder / 'index.html').read_bytes()).hexdigest()
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(Local, directory=str(folder))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=chromium, headless=True)
                try:
                    page = browser.new_page(viewport={'width': 1440, 'height': 1024},
                                            locale='ja-JP', reduced_motion='no-preference')
                    errors = []
                    page.on('pageerror', lambda err: errors.append(str(err)))
                    page.on('response', lambda r: errors.append((r.url, r.status)) if r.status >= 400 else None)
                    page.add_init_script(INIT)
                    page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
                    page.wait_for_function("""() => {
                      const v=document.querySelector('video')
                      return v && !v.paused && v.readyState>=2 && v.currentTime>=2.5 &&
                             (window.benchReady()>=2 || v.currentTime>=6)
                    }""", timeout=45000)
                    data = page.evaluate('controls=>benchRun(8000,controls)', controls)
                    result = summary(data)
                    print(json.dumps(dict(version=browser.version, sha256=digest, controls=controls,
                                          **result, errors=errors), ensure_ascii=False))
                    assert not errors and result['workers']['n'] and result['draws']['n']
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('public'))
    parser.add_argument('--chromium', default='/usr/bin/chromium')
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    benchmark(args.directory, args.controls, args.chromium)
