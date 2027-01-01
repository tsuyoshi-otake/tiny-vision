// From the repository root with Linux, Node.js 24, sharp and Playwright:
// CHROMIUM=/tmp/chromium taskset -c 7 node hl/packed/browser.cjs ../data ../fresh263/data ../trainset/data
// Only synchronous WASM model.run() is timed. No network, workers or rendering.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {chromium}=require('playwright'),sharp=require('sharp')
const read=f=>fs.readFileSync(path.join(__dirname,f))
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const [fixed='../data',fresh='../fresh263/data',train='../trainset/data']=process.argv.slice(2)
const sources=['../sprint/tiny-vision-5k-v26.4.js','tiny-vision-5k-v26.5.js'].map(read)
const weights=['../../release/vision-5k-v26.bin','vision-5k-v26.5.bin'].map(read)
const ledger=read('../parity/results/outputs.jsonl.gz')
const previous=read('../sprint/results/time-browser.json')
assert.equal(sha(ledger),'939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97')
assert.equal(sha(previous),'bcc555106689b96587277e0a1e8fb224a1a39f472e88c30f4bc9f18678401b64')
const prior=JSON.parse(previous)
assert.equal(sha(sources[0]),prior.hashes[2])
assert.equal(sha(weights[0]),'5ad092b354779437e79cf725d6ab9710379a028a910933ea8420e8c8d498fb27')
assert(weights[1].length<=5000 && !weights[0].equals(weights[1]))
const items=require('node:zlib').gunzipSync(ledger).toString().trim().split('\n').slice(1)
 .map(line=>JSON.parse(line).row).filter(r=>r.v262).filter((_,i)=>i%5===0)
const rows=items.map(({id,i,candidate})=>({id,i,boxHash:sha(JSON.stringify(candidate.boxes)),ms:[[],[]]}))
assert.equal(rows.length,18)
assert.deepEqual(rows.map(({id,i,boxHash})=>({id,i,boxHash})),
 prior.rows.map(({id,i,boxHash})=>({id,i,boxHash})))
const warmup={id:313762,jpeg:'08b2bb2406a8e5527150084e8fa492d163f77d59de3d01279af3baf12d11b18a'}
const affinity=fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
assert.match(affinity,/^\d+$/,'Pin this benchmark to a single logical CPU with taskset')
sharp.cache(false)
sharp.concurrency(1)
const args=['--disable-background-networking','--disable-gpu','--single-process','--no-zygote',
 '--js-flags=--max-old-space-size=80 --max-semi-space-size=2']
let chromiumVersion
async function batch(pass,group,modelIndex){
 // One browser at a time. Fresh process per group keeps memory and warm-up symmetric.
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/bin/chromium',headless:true,args})
 try{
  chromiumVersion??=browser.version()
  assert.equal(browser.version(),chromiumVersion)
  const page=await browser.newPage({offline:true})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.addScriptTag({content:sources[modelIndex].toString()})
  await page.evaluate(bytes=>{
   window.unpack=b=>{
    const s=atob(b),out=new Uint8Array(s.length)
    for(let j=0;j<s.length;j++)out[j]=s.charCodeAt(j)
    return out
   }
   window.model=new TinyVision(unpack(bytes))
   if(!model.mix||!model.kernels||model.kernels.native)throw Error('Expected full WASM SIMD photo model')
  },weights[modelIndex].toString('base64'))
  for(const [j,r] of [warmup,...items.slice(group*6,group*6+6)].entries()){
   const file=path.join(!j?train:r.i<500?fixed:fresh,String(r.id).padStart(12,'0')+'.jpg')
   const buf=fs.readFileSync(file)
   assert.equal(sha(buf),r.jpeg)
   const {data,info:{width:w,height:h}}=await sharp(buf).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   if(j)assert.equal(sha(data),r.rgba)
   const result=await page.evaluate(({w,h,b})=>{
    const pixels=unpack(b),start=performance.now()
    const boxes=model.run(pixels,w,h)
    return {boxes,ms:performance.now()-start}
   },{w,h,b:data.toString('base64')})
   assert.deepEqual(errors,[])
   if(j){
    const row=rows[group*6+j-1]
    assert.deepEqual(result.boxes,r.candidate.boxes,'Mismatched detections on '+r.id)
    assert.equal(sha(JSON.stringify(result.boxes)),row.boxHash)
    assert(Number.isFinite(result.ms)&&result.ms>0)
    row.ms[pass][modelIndex]=result.ms
   }
  }
 }finally{await browser.close()}
}
function summarize(samples){
 const meanMs=[0,1].map(i=>samples.reduce((s,x)=>s+x[i],0)/samples.length)
 return {pairs:samples.length,meanMs,change:meanMs[1]/meanMs[0]-1}
}
async function main(){
 const orders=[]
 for(let pass=0;pass<2;pass++)for(let group=0;group<3;group++){
  const order=(pass+group)%2?[1,0]:[0,1]
  for(const i of order)await batch(pass,group,i)
  orders.push({pass,group,order})
  console.error('pass',pass,'group',group,'exact')
 }
 const passes=[0,1].map(pass=>summarize(rows.map(r=>r.ms[pass])))
 const combined=summarize(rows.flatMap(r=>r.ms))
 console.log(JSON.stringify({chromium:chromiumVersion,affinity,args,node:process.version,
  playwright:require('playwright/package.json').version,sharp:sharp.versions.sharp,
  models:['v264','v265'],hashes:sources.map(sha),weightHashes:weights.map(sha),
  weightBytes:weights.map(b=>b.length),ledger:sha(ledger),prior:sha(previous),warmup:warmup.id,
  batch:6,orders,identical:rows.length,passes,combined,rows},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
