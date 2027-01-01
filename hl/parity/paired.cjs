// Isolated photo benchmark. First run compare.cjs and evaluate.py for all
// 540 images. Each new process warms both engines on the same dev image.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawnSync}=require('node:child_process'),sharp=require('sharp')
const [sync,fixed,fresh,train,threadsArg,dest,offset]=process.argv.slice(2)
const threads=+threadsArg
assert([1,8].includes(threads))
const dir=__dirname,root=path.resolve(dir,'../..')
const read=f=>fs.readFileSync(f),load=f=>JSON.parse(read(f))
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex')
const {settings,signature}=load(path.join(sync,'settings.json'))
assert.equal(signature,sha(JSON.stringify(settings)))
for(const [f,digest] of Object.entries(settings.hashes))assert.equal(sha(read(path.join(root,f))),digest)
const items=fs.readdirSync(sync).filter(n=>/^\d{12}\.json$/.test(n)).map(n=>{
 const {row,sha256}=load(path.join(sync,n))
 assert.equal(sha(JSON.stringify(row)),sha256)
 assert.equal(row.signature,signature)
 return row
}).filter(r=>r.order.length===2).sort((a,b)=>a.i-b.i)
assert.equal(items.length,90)
const batch=10
const filename=i=>path.join(dest,'batch-'+i+'.json')
async function run(start){
 sharp.cache(false);sharp.concurrency(1)
 const bytes=read(path.join(root,'release/vision-5k-v26.bin'))
 const out=[],engines={},errors=[]
 function engine(name,Model,createPool){
  const model=new Model(bytes),k=model.kernels
  assert(k)
  const pool=createPool(bytes,{threads,model,onError:e=>errors.push(e.message)})
  let calls=0,cells=0
  if(threads===1){
   const scan=k.scan
   k.scan=function(r,l,...args){
    calls++;cells+=l.size[0]*l.size[1]
    return scan.call(this,r,l,...args)
   }
  }
  engines[name]={close:pool.close,async measure(data,w,h){
   calls=cells=0
   const cpu=process.cpuUsage(),t=process.hrtime.bigint()
   const boxes=await pool.run(data,w,h)
   const ns=Number(process.hrtime.bigint()-t),u=process.cpuUsage(cpu)
   assert.deepEqual(errors,[])
   return {boxes,ns,cpuUs:u.user+u.system,...threads===1?{calls,cells}:{}}
  }}
 }
 engine('v262',require('../../release/tiny-vision-5k-v26.2.js'),require('../../photo-pool.cjs').createPool)
 engine('candidate',require('./tiny-vision-5k-v26.3.js'),require('./photo-pool.cjs').createPool)
 const decode=b=>sharp(b).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 try{
  const warm=await decode(read(path.join(train,'000000313762.jpg')))
  const w=warm.info.width,h=warm.info.height
  const result=await engines.v262.measure(warm.data,w,h)
  assert.deepEqual((await engines.candidate.measure(warm.data,w,h)).boxes,result.boxes)
  for(const r of items.slice(start,start+batch)){
   const jpeg=read(path.join(r.i>=500?fresh:fixed,String(r.id).padStart(12,'0')+'.jpg'))
   assert.equal(sha(jpeg),r.jpeg)
   const {data}=await decode(jpeg)
   const record={i:r.i,id:r.id,order:r.order}
   for(const name of r.order){
    assert.equal(sha(data),r.rgba)
    const {boxes,...time}=await engines[name].measure(data,r.w,r.h)
    assert.deepEqual(boxes,r.candidate.boxes)
    record[name]=time
   }
   out.push(record)
  }
 }finally{await Promise.all(Object.values(engines).map(e=>e.close()))}
 fs.writeFileSync(filename(start),JSON.stringify({signature,threads,out}))
}
function master(){
 fs.mkdirSync(dest,{recursive:true})
 const rows=[]
 for(let j=0;j<items.length;j+=batch){
  if(!fs.existsSync(filename(j))){
   const child=spawnSync(process.execPath,[...process.execArgv,...process.argv.slice(1),String(j)],{stdio:'inherit'})
   if(child.error)throw child.error
   if(child.status!==0)throw Error('Batch '+j+' '+child.signal)
  }
  const data=load(filename(j))
  assert.equal(data.signature,signature)
  assert.equal(data.threads,threads)
  assert.deepEqual(data.out.map(r=>r.id),items.slice(j,j+batch).map(r=>r.id))
  rows.push(...data.out)
  console.log(threads,rows.length,'paired')
 }
 function stats(a){
  const total=(name,k)=>a.reduce((s,r)=>s+r[name][k],0)
  const totals=name=>({ms:total(name,'ns')/a.length/1e6,cpuMs:total(name,'cpuUs')/a.length/1e3,
    ...threads===1?{grids:total(name,'calls'),cells:total(name,'cells')}: {}})
  const v262=totals('v262'),candidate=totals('candidate')
  return {count:a.length,v262,candidate,speedup:v262.ms/candidate.ms,reduction:1-candidate.ms/v262.ms,
   cpuReduction:1-candidate.cpuMs/v262.cpuMs,faster:a.filter(r=>r.candidate.ns<r.v262.ns).length}
 }
 const summary={fixed:stats(rows.slice(0,50)),fresh:stats(rows.slice(50)),combined:stats(rows)}
 console.log(summary)
 const affinity=read('/proc/self/status').toString().match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
 fs.writeFileSync(path.join(dest,'paired-'+threads+'.json'),JSON.stringify({signature,threads,affinity,
  node:process.version,flags:process.execArgv,batch,warmup:313762,summary,rows},null,2)+'\n')
}
if(offset!==undefined)run(+offset).catch(e=>{console.error(e);process.exitCode=1})
else master()
