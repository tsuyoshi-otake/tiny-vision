// Offline Chromium, synchronous WASM. Time only run(), excluding decode,
// data transfer and rendering. Prepare shared input before running models.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {chromium}=require('playwright'),sharp=require('sharp')
const read=f=>fs.readFileSync(path.join(__dirname,f))
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const [fixed,fresh,train]=process.argv.slice(2)
const sources=['../../release/tiny-vision-5k-v26.2.js','../parity/tiny-vision-5k-v26.3.js','tiny-vision-5k-v26.4.js'].map(read)
const model=read('../../release/vision-5k-v26.bin')
const ledger=read('../parity/results/outputs.jsonl.gz')
assert.equal(sha(ledger),'939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97')
const items=require('node:zlib').gunzipSync(ledger).toString().trim().split('\n').slice(1)
 .map(line=>JSON.parse(line).row).filter(r=>r.v262).filter((_,i)=>i%5===0)
assert.equal(items.length,18)
async function main(){
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/bin/chromium',headless:true,
  args:['--disable-background-networking','--disable-gpu','--js-flags=--max-old-space-size=100 --max-semi-space-size=4']})
 try{
  const rows=items.map(r=>({id:r.id,i:r.i,ms:[]}))
  const errors=[]
  for(let group=0;group<3;group++)for(let step=0;step<3;step++){
   const i=(group+step)%3
   const context=await browser.newContext({offline:true})
   const page=await context.newPage()
   page.on('pageerror',e=>errors.push(e.message))
   await page.addScriptTag({content:sources[i].toString()})
   await page.evaluate(bytes=>{
    window.unpack=b=>{
     const s=atob(b),result=new Uint8Array(s.length)
     for(let i=0;i<s.length;i++)result[i]=s.charCodeAt(i)
     return result
    }
    window.model=new TinyVision(unpack(bytes))
    if(!model.kernels||model.kernels.native)throw Error('Expected WASM SIMD')
   },model.toString('base64'))
   for(const [j,r] of [{id:313762},...items.slice(group*6,group*6+6)].entries()){
    const file=path.join(!j?train:r.i<500?fixed:fresh,String(r.id).padStart(12,'0')+'.jpg')
    const buf=fs.readFileSync(file)
    const {data,info:{width:w,height:h}}=await sharp(buf).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
    if(j){assert.equal(sha(buf),r.jpeg);assert.equal(sha(data),r.rgba)}
    const result=await page.evaluate(({w,h,b})=>{
     const pixels=unpack(b),start=performance.now()
     const boxes=model.run(pixels,w,h)
     return {boxes,ms:performance.now()-start}
    },{w,h,b:data.toString('base64')})
    assert.deepEqual(errors,[])
    if(j){
     const record=rows[group*6+j-1]
     const hash=sha(JSON.stringify(result.boxes))
     if(!step)record.boxHash=hash
     assert.equal(record.boxHash,hash)
     record.ms[i]=result.ms
    }
   }
   await context.close()
   console.error('Group',group,'model',i,'exact')
  }
  const meanMs=sources.map((_,i)=>rows.reduce((s,r)=>s+r.ms[i],0)/rows.length)
  console.log(JSON.stringify({chromium:browser.version(),affinity:fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1],
   models:['v262','v263','v264'],hashes:sources.map(sha),warmup:313762,batch:6,orders:[[0,1,2],[1,2,0],[2,0,1]],identical:rows.length,meanMs,
   reduction:1-meanMs[2]/meanMs[0],rows},null,2))
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
