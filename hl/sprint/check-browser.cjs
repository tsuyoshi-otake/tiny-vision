// From the repository root:
// taskset -c 8 node hl/sprint/check-browser.cjs ../trainset > /tmp/browser264.json
// CHROMIUM may point to another installed Chromium executable. The recorded
// offline run used @sparticuz/chromium 143.0.4 via CHROMIUM=/tmp/chromium.
// Offline correctness smoke test only. No timings or camera permissions.
'use strict'
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')
const fs = require('node:fs'), path = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright'), sharp = require('sharp')
const read = fs.readFileSync
const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const digest = obj => sha(JSON.stringify(obj))
const root = path.resolve(__dirname,'../..')
const dataDir = process.argv[2] || '../trainset'
const versions = ['release/tiny-vision-5k-v26.2.js','hl/parity/tiny-vision-5k-v26.3.js',
  'hl/sprint/tiny-vision-5k-v26.4.js']
const names = ['v262','v263','v264']
const sources = versions.map(file => read(path.join(root,file),'utf8'))
const weights = read(path.join(root,'release/vision-5k-v26.bin'))
const pinned = JSON.parse(read(path.join(root,'results/coco26.2.json'))).settings
assert.equal(sha(sources[0]),pinned.js[1])
assert.equal(sha(weights),pinned.weights)
assert.equal(weights.length,5000)

// This function is embedded after each unchanged bundle in a classic Worker.
// Subjobs are routed through the coordinator so it can audit every dispatch,
// including support requests that the detector would silently retry locally.
function workerMain(){
  const pending = new Map()
  let next = 0
  const assist = job => new Promise(resolve => {
    pending.set(++next,resolve)
    postMessage({job,id:next})
  })
  self.onmessage = async ({data:msg}) => {
    if(msg.id){
      pending.get(msg.id)(msg.value)
      pending.delete(msg.id)
      return
    }
    try{
      const model = new TinyVision(msg.weights)
      if(!model.kernels) throw Error('Worker SIMD unavailable')
      const {frame,view,secondHeight} = msg.job
      const value = await model.photoJob(frame,assist,msg.threads,view,secondHeight)
      if(pending.size || !value) throw Error('Incomplete worker response')
      postMessage({value})
    }catch(e){ postMessage({error:e.stack || String(e)}) }
  }
}

async function browserMain({workerSource,bytes,inputs,threads}){
  const unpack = str => Uint8Array.from(atob(str),ch => ch.charCodeAt(0))
  const weights = unpack(bytes), model = new TinyVision(weights)
  if(!model.kernels || !model.mix) throw Error('Photo SIMD unavailable')
  const url = URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}))
  const active = new Set(), outputs = [], errors = []
  let views
  function dispatch(job){
    return new Promise((resolve,reject) => {
      const worker = new Worker(url)
      active.add(worker)
      const timer = setTimeout(() => fail('Worker timeout'),60000)
      function cleanup(){
        active.delete(worker)
        worker.terminate()
        clearTimeout(timer)
      }
      function fail(reason){
        errors.push(String(reason))
        cleanup()
        reject(Error(String(reason)))
      }
      worker.onerror = e => fail(e.message)
      worker.onmessageerror = () => fail('Worker message error')
      worker.onmessage = async ({data:msg}) => {
        if(msg.error) return fail(msg.error)
        if(msg.job){
          try{ worker.postMessage({id:msg.id,value:await dispatch(msg.job)}) }
          catch(e){ fail(e) }
          return
        }
        views.push(job.view)
        cleanup()
        resolve(msg.value)
      }
      worker.postMessage({weights,threads,job})
    })
  }
  try{
    for(const {rgba,width,height} of inputs){
      views = []
      const data = unpack(rgba)
      const photo = model.run(data,width,height)
      const pool = await model.photoJob({data,width,height},dispatch,threads)
      if(errors.length || active.size) throw Error(errors.join('\n') || 'Undrained workers')
      const fast = time => model.run(data,width,height,{fast:true,time})
      model.reset()
      const video = fast(null), first = fast(0), next = fast(1/30)
      model.reset()
      const reset = fast(0)
      outputs.push({photo,pool,video,first,next,reset,views:views.sort((a,b) => a-b)})
    }
    return outputs
  }finally{
    for(const worker of active) worker.terminate()
    URL.revokeObjectURL(url)
  }
}

// Load the actual standalone page. Observe the worker's reply without
// changing inference or the document. Also check the final painted overlay.
async function standalone(browser){
  const id = 313762
  const jpg = path.resolve(dataDir,'data',String(id).padStart(12,'0')+'.jpg')
  const report = {id,jpegSHA256:sha(read(jpg)),pages:{}}
  let reference
  for(const [i,version] of versions.entries()){
    const file = version.replace(/\.js$/,'.html'), html = path.join(root,file)
    const source = read(html,'utf8')
    assert.equal(source.split(sources[i]).length,2,'Standalone bundle mismatch: '+file)
    assert(source.includes(weights.toString('base64')),'Standalone weights mismatch: '+file)
    const faults = [], context = await browser.newContext({offline:true,serviceWorkers:'block'})
    context.on('request',r => {if(/^https?:/.test(r.url())) faults.push(r.url())})
    const page = await context.newPage()
    page.on('pageerror',e => faults.push(e.message))
    await page.addInitScript(() => {
      const post = Worker.prototype.postMessage, watched = new WeakSet()
      window.photoReplies = []
      Worker.prototype.postMessage = function(...args){
        if(!watched.has(this)){
          watched.add(this)
          this.addEventListener('message',({data}) => {
            if(Array.isArray(data?.boxes)) window.photoReplies.push(structuredClone(data.boxes))
          })
        }
        return post.apply(this,args)
      }
    })
    await page.goto(pathToFileURL(html).href)
    assert((await page.title()).includes('v26.'+(i+2)))
    assert(await page.locator('#mix').isChecked())
    assert(!(await page.locator('#gpu').isChecked()))
    await page.locator('#pick').setInputFiles(jpg)
    await page.waitForFunction(() => /ms.*検出/.test(document.getElementById('speed').textContent),
      null,{timeout:60000})
    const {replies,width,height,canvas,count} = await page.evaluate(() => {
      const overlay = document.getElementById('marked')
      return {replies:window.photoReplies,width:overlay.width,height:overlay.height,
        canvas:overlay.toDataURL(),count:document.getElementById('people').textContent}
    })
    assert.equal(replies.length,1)
    assert.equal(count,String(replies[0].length))
    assert(width>0 && height>0 && canvas.startsWith('data:image/png;base64,'))
    const result = {width,height,count:+count,boxes:replies[0],overlaySHA256:sha(canvas)}
    if(reference) assert.deepEqual(result,reference)
    else reference = result
    report.pages[file] = {title:await page.title(),sha256:sha(source)}
    await context.close()
    assert.deepEqual(faults,[])
  }
  const {boxes,...info} = reference
  return {...report,...info,boxesSHA256:digest(boxes)}
}

async function main(){
  const labels = JSON.parse(read(path.join(dataDir,'labels.json')))
  const inputs = []
  // Preselected development photos only, i % 10 == 0. Bound browser memory.
  for(const index of [20,90,110]){
    const id = labels[index].id
    const jpg = read(path.join(dataDir,'data',String(id).padStart(12,'0')+'.jpg'))
    const {data,info:{width,height,channels}} = await sharp(jpg)
      .resize(288,288,{fit:'inside'}).toColourspace('srgb').ensureAlpha().raw()
      .toBuffer({resolveWithObject:true})
    assert.equal(channels,4)
    inputs.push({id,index,width,height,jpegSHA256:sha(jpg),rgbaSHA256:sha(data),rgba:data.toString('base64')})
  }
  const threads = 8
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM || '/usr/bin/chromium',
    headless:true,args:['--disable-background-networking','--disable-sync','--disable-gpu',
      '--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND']})
  try{
    const actual = [], faults = []
    for(const source of sources){
      const context = await browser.newContext({offline:true,serviceWorkers:'block'})
      context.on('request',r => {if(/^https?:/.test(r.url())) faults.push(r.url())})
      const page = await context.newPage()
      page.on('pageerror',e => faults.push(e.message))
      await page.addScriptTag({content:source})
      const workerSource = source + '\n;(' + workerMain.toString() + ')()'
      const out = await page.evaluate(browserMain,{workerSource,bytes:weights.toString('base64'),inputs,threads})
      await context.close()
      assert.deepEqual(faults,[])
      for(const {photo,pool,first,next,reset,video} of out){
        assert.deepEqual(pool,photo)
        assert.deepEqual(first,reset)
        assert.deepEqual(first.map(({id,trail,...box}) => box),video)
        assert.deepEqual(next.map(box => box.id),first.map(box => box.id))
        assert(next.every(box => box.trail.length===2))
      }
      const views = out.flatMap(record => record.views)
      for(const v of [-3,-2,-1,2,3,4]) assert(views.includes(v),'Untested worker view '+v)
      assert(out.some(record => record.video.length))
      actual.push(out)
    }
    const records = inputs.map(({rgba,...frame},i) => {
      const {views,...before} = actual[0][i]
      const completedViews = {}
      for(const [j,out] of actual.entries()){
        const {views,...after} = out[i]
        assert.deepEqual(after,before)
        completedViews[names[j]] = views
      }
      return {...frame,photoCount:before.photo.length,videoCount:before.video.length,
        photoSHA256:digest(before.photo),videoSHA256:digest(before.video),
        tracksSHA256:digest([before.first,before.next]),completedViews}
    })
    const html = await standalone(browser)
    console.log(JSON.stringify({passed:true,offline:true,chromium:browser.version(),
      playwright:require('playwright/package.json').version,node:process.version,sharp:sharp.versions.sharp,
      threads,weightsSHA256:sha(weights),bundleSHA256:Object.fromEntries(versions.map((v,i)=>[v,sha(sources[i])])),
      checks:['run','photoJob with Web Workers','fast video','two-frame tracking','reset','standalone HTML upload, worker boxes and overlay'],records,html},null,2))
  }finally{ await browser.close() }
}
main().catch(err => {console.error(err);process.exitCode=1})
