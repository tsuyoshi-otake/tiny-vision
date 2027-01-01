// Replay the sealed rows from benchmark.cjs. Use their actual photo order,
// warmup interval and CPU mask. Only fixed uses archived v26.2 and local
// times. The original serial refined timing is always from a separate pass.
'use strict'
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const {createHash}=require('node:crypto'), sharp=require('sharp')
const [fixed,fresh,out,stage]=process.argv.slice(2)
const live=stage!=='fixed'
const dir=path.join(out,stage==='fresh'?'fresh':'fixed')
const images=stage==='fresh'?path.join(fresh,'data'):fixed
const target=path.join(out,'parallel',stage)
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
for(const [p,h] of Object.entries(original.candidate))
  assert.equal(sha(read(path.resolve(__dirname,p))),h,p)
const manifest=read(path.join(__dirname,'results/parallel.sha256'))
const candidate={}
for(const line of manifest.toString().trim().split(/\r?\n/)){
  const [h,p]=line.split(/\s+/)
  assert.equal(sha(read(path.resolve(__dirname,p))),h,p)
  candidate[p]=h
}
for(const p of ['parallel.cjs','shards','local.json','delta.json','calibration.json','verify-boxes',
  '../pipe.cjs','../../release/tiny-vision-5k-v26.2.js','../../release/vision-5k-v26.bin']){
  assert(candidate[p],p)
  if(original.candidate[p])assert.equal(candidate[p],original.candidate[p],p)
}
const settings={stage,live,source:sha(read(ledger)),script:sha(read(__filename)),
  manifest:sha(manifest),candidate,affinity:original.affinity,cpu:original.cpu,
  node:original.node,sharp:original.sharp,workers:8,batch:original.batch,
  warmup:original.warmup,repeats:1,archived:live?['serial']:['serial','v262','local']}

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
      assert.equal(row.id,prior[rows.length].id)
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
  const base=load(path.join(dir,'base',key+'.json'))
  assert.equal(base.id,r.id)
  assert.equal(base.rgba,r.rgba)
  const boxes={v262:base.boxes}
  for(const name of ['local','refined']){
    const bytes=read(path.join(dir,name,key+'.json'))
    assert.equal(sha(bytes),r.prediction[name])
    const record=JSON.parse(bytes)
    assert.equal(record.id,r.id)
    boxes[name==='refined'?'parallel':name]=record.boxes
  }
  return {args:[data,info.width,info.height],boxes}
}

async function measure(log){
  const errors=[], runners={parallel:await require('./parallel.cjs').createParallel()}
  try{
    if(live){
      runners.local=await require('../hybrid/hybrid.cjs').createHybrid({mode:'local'})
      runners.v262=require('../../photo-pool.cjs').createPool(read('release/vision-5k-v26.bin'),
        {threads:8,onError:e=>errors.push(e.message)})
    }
    const begin=log.rows.length
    for(let i=begin;i<Math.min(begin+settings.batch,prior.length);i++){
      const r=prior[i],{args,boxes}=await decode(r)
      const order=live?r.order.map(k=>k==='refined'?'parallel':k):['parallel']
      const ns={v262:r.ns.v262,local:r.ns.local,serial:r.ns.refined}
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
      const stats=structuredClone(runners.parallel.lastStats)
      for(const v of Object.values(stats))assert(Number.isFinite(v))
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
  const [v262,local,serial,parallel]=['v262','local','serial','parallel'].map(times)
  return {images:n,v262,local,serial,parallel,v262SeparatePass:!live,localSeparatePass:!live,
    parallelVsV262:v262.totalMs/parallel.totalMs,parallelVsLocal:local.totalMs/parallel.totalMs,
    parallelVsSerialSeparatePass:serial.totalMs/parallel.totalMs,
    fasterThanLocal:rows.filter(r=>r.ns.parallel<r.ns.local).length,
    fasterThanV262:rows.filter(r=>r.ns.parallel<r.ns.v262).length}
}

async function main(){
  sharp.cache(false)
  sharp.concurrency(1)
  const log=resume()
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
