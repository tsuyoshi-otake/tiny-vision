// Optional release-HTML check. Requires Playwright and Chromium.
// CHROMIUM_BIN=/path/to/chromium node bench/browser262.cjs 3
'use strict'
const {chromium}=require('playwright')
const sharp=require('sharp'),assert=require('node:assert/strict')
const {resolve}=require('node:path'),{pathToFileURL}=require('node:url')
const versions=['26.1','26.2']
const repeats=Number(process.argv[2]??3)
const origin=process.argv[3]??'file'
assert(['file','http'].includes(origin))
assert(Number.isSafeInteger(repeats)&&repeats>0)

async function open(browser,v){
 const page=await browser.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 // Observe the existing demo worker's replies. Do not replace detection,
 // change device capabilities or provide precomputed boxes.
 await page.addInitScript(()=>{
  const Native=window.Worker
  window.replies=[]
  window.created=0
  window.Worker=class extends Native{
   constructor(...args){
    super(...args)
    window.created++
    this.addEventListener('message',e=>{
     if(e.data?.boxes)window.replies.push(e.data)
    })
   }
  }
 })
 const file=resolve(__dirname,'../release/tiny-vision-5k-v'+v+'.html')
 if(origin==='http'){
  // Same standalone HTML under a non-opaque origin. Serve from the test
  // process only, so the public site and its gallery are never contacted.
  const url='http://127.0.0.1/v'+v+'.html'
  await page.route(url,route=>route.fulfill({path:file,contentType:'text/html'}))
  await page.goto(url)
 }else await page.goto(pathToFileURL(file).href)
 assert.equal(await page.title(),'tiny-vision 5K v'+v+' | 5,000 B')
 const device=await page.evaluate(()=>({threads:navigator.hardwareConcurrency,memoryGB:navigator.deviceMemory}))
 let index=0
 async function detect(input){
  await page.bringToFront()
  await page.locator('#pick').setInputFiles(input)
  await page.waitForFunction(n=>window.replies.length>n,index,{timeout:90000})
  const result=await page.evaluate(n=>({...window.replies[n],created:window.created}),index++)
  assert.equal(result.reused,false)
  assert(!result.gpu)
  assert(await page.locator('#mix').isChecked())
  assert.equal(await page.locator('#error').textContent(),'')
  assert.deepEqual(errors,[])
  result.workers=page.workers().length
  return result
 }
 return {detect,device}
}

function aggregate(rows){
 const mean=k=>rows.flatMap(row=>row.ms[k]).reduce((s,x)=>s+x,0)/(rows.length*repeats)
 const a=mean('26.1'),b=mean('26.2')
 const ratios=rows.flatMap(row=>row.ms['26.1'].map((t,i)=>1-row.ms['26.2'][i]/t)).sort((a,b)=>a-b)
 const median=(ratios[Math.floor(ratios.length/2)]+ratios[Math.floor((ratios.length-1)/2)])/2
 const round=x=>Math.round(x*100)/100
 return {meanMs:{'26.1':round(a),'26.2':round(b)},reductionPct:round(100*(1-b/a)),medianPairedPct:round(100*median)}
}
async function main(){
 const inputs=[],rows=[]
 for(const width of [640,960])for(const name of ['station','qfront','crossing','rain']){
  const file=resolve(__dirname,'../samples/'+name+'.webp')
  const {data,info}=await sharp(file).resize({width}).ensureAlpha().png().toBuffer({resolveWithObject:true})
  inputs.push({name:name+'.png',mimeType:'image/png',buffer:data})
  rows.push({name,width,height:info.height,ms:{'26.1':[],'26.2':[]}})
 }
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_BIN,args:['--disable-gpu','--disable-dev-shm-usage']})
 try{
  const pages={},firstMs={},firstWorkers={},reference=[]
  for(const v of versions){
   pages[v]=await open(browser,v)
   const result=await pages[v].detect(inputs[0])
   firstMs[v]=Math.round(result.ms*100)/100
   firstWorkers[v]=result.workers
   if(v==='26.2'&&pages[v].device.threads>=4&&!(pages[v].device.memoryGB<4))
    assert(result.workers>=4,'Helper workers did not start')
   reference[0]??=result.boxes
   assert.deepEqual(result.boxes,reference[0])
  }
  const device=pages['26.2'].device
  assert.deepEqual(pages['26.1'].device,device)
  for(let trial=0;trial<repeats;trial++)for(const [i,input] of inputs.entries()){
   const row=rows[i]
   for(let k=0;k<2;k++){
    const v=versions[(k+i+trial)%2]
    const {boxes,ms,width,height,created}=await pages[v].detect(input)
    assert.equal(width,row.width)
    assert.equal(height,row.height)
    if(v==='26.2')assert.equal(created,1,'Expected to reuse the main photo worker')
    reference[i]??=boxes
    assert.deepEqual(boxes,reference[i],row.name+' '+width+' '+v)
    row.detections=boxes.length
    row.ms[v].push(Math.round(ms*100)/100)
   }
   console.error(trial+1,row.name,row.width,JSON.stringify(row.ms))
  }
  console.log(JSON.stringify({chromium:browser.version(),playwright:require('playwright/package.json').version,
   origin,device,repeats,firstMs,firstWorkers,all:aggregate(rows),byWidth:[640,960].map(width=>({width,...aggregate(rows.filter(r=>r.width===width))})),rows},null,2))
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
