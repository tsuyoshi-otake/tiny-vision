// Use the same Chromium build as v26.4 for bytewise canvas comparisons.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url')
const expected=require('../sprint/results/browser.json').html
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
async function check(){
 const jpg=path.join(process.argv[2]||'../trainset/data',String(expected.id).padStart(12,'0')+'.jpg')
 const html=path.join(__dirname,'tiny-vision-5k-v26.5.html')
 const model=fs.readFileSync(path.join(__dirname,'vision-5k-v26.5.bin'))
 assert.equal(sha(fs.readFileSync(jpg)),expected.jpegSHA256)
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/bin/chromium',
  headless:true,args:['--disable-background-networking','--disable-gpu','--disable-sync']})
 try{
  const page=await browser.newPage({offline:true,serviceWorkers:'block',acceptDownloads:true})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  await page.addInitScript(()=>{
   const post=Worker.prototype.postMessage,seen=new WeakSet()
   window.replies=[]
   Worker.prototype.postMessage=function(...args){
    if(!seen.has(this)){
     seen.add(this)
     this.addEventListener('message',({data})=>{
      if(Array.isArray(data?.boxes))window.replies.push(structuredClone(data.boxes))
     })
    }
    return post.apply(this,args)
   }
  })
  await page.goto(pathToFileURL(html).href)
  await page.locator('#byte-link').click()
  assert.match(await page.locator('#hl-rule').innerText(),/4 B.*5,000 B/)
  assert.equal(await page.locator('.byte-table tbody tr').count(),55)
  const promise=page.waitForEvent('download')
  await page.locator('#bytes').click()
  const download=await promise
  assert.equal(download.suggestedFilename(),'vision-5k-v26.5.bin')
  assert.deepEqual(fs.readFileSync(await download.path()),model)
  await page.locator('#pick').setInputFiles(jpg)
  await page.waitForFunction(()=>/ms.*検出/.test(document.querySelector('#speed').textContent),null,{timeout:60000})
  const {replies,count,canvas}=await page.evaluate(()=>({
   replies:window.replies,count:Number(document.querySelector('#people').textContent),
   canvas:document.querySelector('#marked').toDataURL()}))
  assert.equal(replies.length,1)
  const boxesSHA256=sha(JSON.stringify(replies[0])),overlaySHA256=sha(canvas)
  assert.equal(count,expected.count)
  assert.equal(boxesSHA256,expected.boxesSHA256)
  assert.equal(overlaySHA256,expected.overlaySHA256)
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({passed:true,chromium:browser.version(),id:expected.id,
   count,boxesSHA256,overlaySHA256,htmlSHA256:sha(fs.readFileSync(html)),modelSHA256:sha(model),
   modelBytes:model.length,rows:55,errors},null,2))
 }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
