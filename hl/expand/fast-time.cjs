// Replay the sealed rows from benchmark.cjs. Use their actual photo order,
// warmup interval and CPU mask. Only fixed uses archived v26.2 and previous
// times. Round 7 expanded times (original) are always from a separate pass.
'use strict'
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const {createHash}=require('node:crypto'), sharp=require('sharp')
const [fixed,fresh,out,stage]=process.argv.slice(2)
assert(['fixed','fresh','spot'].includes(stage))
const live=stage!=='fixed'
const dir=path.join(out,stage==='fresh'?'fresh':'fixed')
const images=stage==='fresh'?path.join(fresh,'data'):fixed
const target=path.join(out,'fast',stage)
const ledger=path.join(out,'bench',stage+'.json')
const read=fs.readFileSync, load=p=>JSON.parse(read(p))
const sha=b=>createHash('sha256').update(b).digest('hex')
const digest=o=>sha(JSON.stringify(o))
const {settings:original,rows:prior,checkpoint}=load(ledger)
assert.equal(prior.length,{fixed:500,fresh:200,spot:50}[stage])
assert.equal(original.stage,stage)
assert.equal(prior.reduce((h,r)=>digest([h,r]),digest(original)),checkpoint)
assert.equal(original.script,sha(read(path.join(__dirname,'benchmark.cjs'))))
assert.equal(original.pool,sha(read('photo-pool.cjs')))
assert.equal(original.node,process.version)
assert.equal(original.sharp,sharp.versions.sharp)
assert.equal(original.cpu,require('node:os').cpus()[0].model.trim())
assert.equal(read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1],original.affinity)
assert.equal(original.affinity,'0-7')
assert.equal(original.js,sha(read('release/tiny-vision-5k-v26.2.js')))
assert.equal(original.weights,sha(read('release/vision-5k-v26.bin')))
function verifyManifest(folder,name,expected){
  const bytes=read(path.join(folder,'results',name))
  const files={}
  for(const line of bytes.toString().trim().split(/\r?\n/)){
    const [h,p]=line.split(/\s+/)
    assert(p&&!Object.hasOwn(files,p)&&/^[a-f0-9]{64}$/.test(h),line)
    assert.equal(sha(read(path.resolve(folder,p))),h,p)
    files[p]=h
  }
  if(expected)assert.deepEqual({sha256:sha(bytes),files},expected)
  return {bytes,files}
}
verifyManifest(__dirname,'frozen.sha256',original.candidate)
verifyManifest(path.resolve(__dirname,'../refine'),'parallel.sha256',original.previous)
const {bytes:manifest,files:candidate}=verifyManifest(__dirname,'fast.sha256')
assert(candidate['fast.cjs']&&original.candidate.files['expand.cjs'])
for(const [p,h] of Object.entries(original.candidate.files)){
  if(p!=='expand.cjs')assert.equal(candidate[p],h,p)
}
if(stage==='spot'){
  const fixedFile=path.join(out,'bench','fixed.json')
  assert.equal(sha(read(fixedFile)),original.fixedReport)
  const sealed=load(fixedFile)
  for(const [i,r] of prior.entries()){
    const old=sealed.rows[i]
    assert.equal(r.id,old.id)
    assert.equal(r.rgba,old.rgba)
    assert.deepEqual(r.prediction,old.prediction)
  }
}
const settings={stage,live,source:sha(read(ledger)),script:sha(read(__filename)),
  manifest:sha(manifest),candidate,affinity:original.affinity,cpu:original.cpu,
  node:original.node,sharp:original.sharp,workers:8,batch:original.batch,
  warmup:original.warmup,repeats:1,archived:live?['original']:['original','v262','previous']}

function resume(){
  const file=target+'.jsonl', rows=[]
  let h=digest(settings)
  if(fs.existsSync(file)){
    const bytes=read(file), size=bytes.lastIndexOf(10)+1
    // A killed writer may have left a truncated final line.
    if(size<bytes.length)fs.truncateSync(file,size)
    for(const line of bytes.subarray(0,size).toString().split('\n').filter(Boolean)){
      const {row,sha256}=JSON.parse(line)
      h=digest([h,row])
      assert.equal(sha256,h,'Checkpoint inputs or output changed')
      const r=prior[rows.length]
      for(const key of ['i','id','split','group','rgba'])assert.equal(row[key],r[key])
      assert.equal(row.ns.original,r.ns.expanded)
      if(!live)for(const key of ['v262','previous'])assert.equal(row.ns[key],r.ns[key])
      rows.push(row)
    }
  }
  function append(row){
    h=digest([h,row])
    fs.appendFileSync(file,JSON.stringify({row,sha256:h})+'\n',{flush:true})
    rows.push(row)
  }
  return {rows,append,get checkpoint(){return h}}
}

async function decode(r){
  const key=String(r.id).padStart(12,'0')
  const jpg=read(path.join(images,key+'.jpg'))
  assert.equal(sha(jpg),r.jpeg)
  const {data,info}=await sharp(jpg).toColourspace('srgb').ensureAlpha().raw()
    .toBuffer({resolveWithObject:true})
  assert.equal(sha(data),r.rgba)
  const bytes=read(path.join(dir,'base',key+'.json'))
  if(stage==='fresh')assert.equal(sha(bytes),r.prediction.v262)
  const base=JSON.parse(bytes)
  assert.equal(info.width,base.w)
  assert.equal(info.height,base.h)
  assert.equal(base.jpeg,r.jpeg)
  assert.equal(base.id,r.id)
  assert.equal(base.rgba,r.rgba)
  const boxes={v262:base.boxes}
  for(const name of ['previous','expanded']){
    const bytes=read(path.join(dir,name,key+'.json'))
    assert.equal(sha(bytes),r.prediction[name])
    const record=JSON.parse(bytes)
    assert.equal(record.id,r.id)
    boxes[name==='expanded'?'fast':name]=record.boxes
  }
  return {args:[data,info.width,info.height],boxes}
}

async function measure(log){
  const errors=[], runners={fast:await require('./fast.cjs').createExpanded()}
  try{
    if(live){
      runners.previous=await require('../refine/parallel.cjs').createParallel()
      runners.v262=require('../../photo-pool.cjs').createPool(read('release/vision-5k-v26.bin'),
        {threads:8,onError:e=>errors.push(e.message)})
    }
    const begin=log.rows.length
    for(let i=begin;i<Math.min(begin+settings.batch,prior.length);i++){
      const r=prior[i],{args,boxes}=await decode(r)
      const order=live?r.order.map(k=>k==='expanded'?'fast':k):['fast']
      const ns={v262:r.ns.v262,previous:r.ns.previous,original:r.ns.expanded}
      const warmup=i===begin
      for(let trial=warmup?0:1;trial<=1;trial++)for(const name of order){
        const engine=runners[name],start=process.hrtime.bigint()
        const actual=await engine.run(...args)
        const elapsed=Number(process.hrtime.bigint()-start)
        assert.deepEqual(errors,[])
        assert.deepEqual(actual,boxes[name],name+' output mismatch on '+r.id)
        assert.equal(sha(args[0]),r.rgba)
        if(trial)ns[name]=elapsed
      }
      const stats=structuredClone(runners.fast.lastStats)
      for(const v of Object.values(stats))assert(Number.isFinite(v))
      for(const k of ['v262','previous','original','fast'])assert(Number.isSafeInteger(ns[k])&&ns[k]>0,k)
      log.append({i,id:r.id,group:r.group,split:r.split,rgba:r.rgba,order,warmup,ns,stats})
      if(warmup||(i+1)%10===0)console.error(stage,i+1,'of',prior.length,
        'RSS MiB',Math.round(process.memoryUsage.rss()/2**20))
    }
  }finally{
    await Promise.all(Object.values(runners).map(r=>r.close()))
  }
}

function summary(rows){
  const n=rows.length
  function times(name){
    const v=rows.map(r=>r.ns[name]).sort((a,b)=>a-b)
    const totalMs=v.reduce((s,x)=>s+x,0)/1e6
    return {totalMs,meanMs:totalMs/n,medianMs:(v[(n-1)>>1]+v[n>>1])/2e6,p95Ms:v[Math.ceil(.95*n)-1]/1e6}
  }
  const [v262,previous,original,fast]=['v262','previous','original','fast'].map(times)
  return {images:n,v262,previous,original,fast,v262SeparatePass:!live,previousSeparatePass:!live,
    fastVsV262:v262.totalMs/fast.totalMs,fastVsPrevious:previous.totalMs/fast.totalMs,
    fastVsOriginalSeparatePass:original.totalMs/fast.totalMs,
    fasterThanPrevious:rows.filter(r=>r.ns.fast<r.ns.previous).length,
    fasterThanV262:rows.filter(r=>r.ns.fast<r.ns.v262).length}
}

async function main(){
  sharp.cache(false)
  sharp.concurrency(1)
  const log=resume()
  assert(log.rows.length<=prior.length)
  if(log.rows.length<prior.length)await measure(log)
  if(log.rows.length<prior.length){process.exitCode=75;return}
  const results={[stage]:summary(log.rows)}
  if(stage==='fresh')for(const g of ['people','background'])
    results[g]=summary(log.rows.filter(r=>r.group===g))
  const bytes=JSON.stringify({settings,checkpoint:log.checkpoint,rows:log.rows,results})+'\n'
  fs.writeFileSync(target+'.tmp',bytes)
  fs.renameSync(target+'.tmp',target+'.json')
  fs.writeFileSync(target+'.sha256',sha(bytes)+'  '+stage+'.json\n')
  console.error(JSON.stringify(results))
}
main().catch(e=>{console.error(e);process.exitCode=1})
