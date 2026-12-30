"""Check frame selection, looping and return to an unbuffered segment in Chromium."""
from functools import partial
from http.server import ThreadingHTTPServer
import hashlib,json
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright
from playback import Local

def check():
 directory=Path('public')
 digest=hashlib.sha256((directory/'index.html').read_bytes()).hexdigest()
 with ThreadingHTTPServer(('127.0.0.1',0),partial(Local,directory=str(directory))) as server,sync_playwright() as pw:
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True)
    page=browser.new_page(viewport={'width':1024,'height':800},reduced_motion='no-preference')
    requests=[];errors=[];states=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:requests.append(r.url.split('/')[-1]) if 'shibuya/' in r.url else None)
    page.on('response',lambda r:errors.append([r.url,r.status])if r.status>=400 else None)
    def wait(expr):
        page.wait_for_function('() => {const v=document.querySelector("video");return v&&!v.seeking&&v.readyState>=2&&('+expr+')}',timeout=24000)
    def inspect(tag):
        data=page.evaluate("""()=>{let v=document.querySelector("video"),b=v.buffered;return {t:v.currentTime,duration:v.duration,ready:v.readyState,source:v.src.split(':')[0],buffers:Array.from({length:b.length},(_,i)=>[b.start(i),b.end(i)])}}""")
        states.append([tag,data])
        assert data['source']=='blob' and abs(data['duration']-66)<.1,data
    def frame(t):
        return page.evaluate("""async t=>{const v=document.querySelector('video'), c=document.createElement('canvas');c.width=32;c.height=18
        if(t!==null)await new Promise(resolve=>{v.addEventListener('seeked',resolve,{once:true});v.currentTime=t})
        await new Promise(resolve=>setTimeout(resolve,200));const ctx=c.getContext('2d');ctx.drawImage(v,0,0,c.width,c.height);return Array.from(ctx.getImageData(0,0,c.width,c.height).data)}""",t)
    def diff(a,b):return round(sum(abs(x-y)for x,y in zip(a,b))/len(a),3)
    try:
        page.goto(f'http://127.0.0.1:{server.server_port}/')
        wait('v.currentTime>.3');inspect('start')
        page.locator('#person').uncheck()
        page.locator('#pause').click()
        wait('v.paused')
        page.locator('#skip').click()
        wait('Math.abs(v.currentTime-32.05)<.02');inspect('second scene')
        cut=frame(None);before=frame(31.92);after=frame(32.24)
        assert diff(cut,after)<diff(cut,before),(diff(cut,after),diff(cut,before))
        page.locator('#pause').click()
        wait('!v.paused')
        page.evaluate('document.querySelector("video").currentTime=65.3')
        wait('v.currentTime>65');inspect('last')
        wait('v.currentTime<5&&v.currentTime>.1');inspect('loop')
        page.evaluate('document.querySelector("video").currentTime=24.4')
        wait('v.currentTime>24.45&&v.currentTime<29');inspect('gap')
        page.locator('#restart').click()
        wait('v.currentTime<5&&v.currentTime>.1');inspect('restart')
        assert not errors,errors
        assert requests.count('init.mp4')==requests.count('view00.m4s')==1,requests
        print(json.dumps(dict(sha256=digest,browser=browser.version,requests=requests,states=states,before=diff(cut,before),after=diff(cut,after)),indent=2))
    except Exception:
        print(states,requests,errors)
        raise
    finally:
        browser.close();server.shutdown();thread.join()
if __name__=='__main__':check()
