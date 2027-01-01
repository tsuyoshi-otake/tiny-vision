// From the repository root. All ranges are zero-based, end exclusive.
// node hl/sprint/bench.cjs check --threads 1 --start 0 --end 540 --out /tmp/exp264
// taskset -c 0-7 node hl/sprint/bench.cjs time --threads 8 --out /tmp/exp264
// --backend native (default) requires conv.node. --backend wasm forces the fallback.
// The check can run in disjoint ranges. Never run timings concurrently.
// Timing indices refer to 90 photos and must start/end on 10-image boundaries.
// Re-run to resume. One process per engine and batch bounds worker memory.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawnSync}=require('node:child_process'),sharp=require('sharp')
const mode=process.argv[2]
assert(['check','time'].includes(mode),'Expected check or time')
const time=mode==='time'
const defaults={backend:'native',out:'/tmp/exp264',fixed:'../data',fresh:'../fresh263/data',train:'../trainset/data',
  start:'0',end:time?'90':'540',threads:time?'8':'1',batch:time?'10':'45'}
const {values:args}=require('node:util').parseArgs({args:process.argv.slice(3),
  options:Object.fromEntries(Object.entries(defaults).map(([k,v])=>[k,{type:'string',default:v}]))})
const [start,end,threads,batch]=['start','end','threads','batch'].map(k=>Number(args[k]))
assert([start,end,batch].every(Number.isSafeInteger)&&[1,8].includes(threads))
assert(start>=0&&start<end&&end<=(time?90:540)&&batch>0)
if(time)assert(batch===10&&start%10===0&&end%10===0)
const backend=args.backend
assert(['native','wasm'].includes(backend))
const root=path.resolve(__dirname,'../..'),dest=path.join(args.out,mode+'-'+backend+'-'+threads)
const read=fs.readFileSync,sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const digest=x=>sha(JSON.stringify(x))
const reference=read(path.join(root,'hl/parity/results/outputs.jsonl.gz'))
const archive=sha(reference)
assert.equal(archive,'939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97')
const [header,...docs]=require('node:zlib').gunzipSync(reference).toString().trim().split('\n').map(JSON.parse)
assert.equal(header.signature,digest(header.settings))
for(const [file,h] of Object.entries(header.settings.hashes))assert.equal(sha(read(path.join(root,file))),h,file)
const rows=docs.map(({row,sha256},i)=>{
  assert.equal(row.signature,header.signature)
  assert.equal(digest(row),sha256)
  assert.equal(row.i,i)
  assert.equal(Boolean(row.v262),i>=500||i%10===0)
  if(row.v262)assert.deepEqual(row.candidate.boxes,row.v262.boxes)
  return row
})
assert.equal(rows.length,540)
assert.equal(new Set(rows.map(r=>r.id)).size,540)
const items=time?rows.filter(r=>r.v262):rows
const models=['v262','v263','v264']
const files={
  v262:['../../release/tiny-vision-5k-v26.2.js','../../photo-pool.cjs'],
  v263:['../parity/tiny-vision-5k-v26.3.js','../parity/photo-pool.cjs'],
  v264:['./tiny-vision-5k-v26.4.js','./photo-pool.cjs']
}
const bytes=read(path.join(root,'release/vision-5k-v26.bin'))
const affinity=read('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
const settings={archive,mode,threads,batch,backend,
  addon:backend==='native'?sha(read(path.join(__dirname,'conv.node'))):null,
  script:sha(read(__filename)),node:process.version,
  sharp:sharp.versions.sharp,cpu:require('node:os').cpus()[0].model.trim(),
  weights:sha(bytes),hashes:Object.fromEntries(models.map(m=>[m,files[m].map(f=>sha(read(path.resolve(__dirname,f))))])),
  warmup:time?313762:null,affinity:time?affinity:null}
const signature=digest(settings)
const order=j=>time?models.map((_,k)=>models[(k+j/10)%3]):['v264']
const filename=(j,m)=>path.join(dest,j+'-'+m+'.json')
function cached(j,m){
  const file=filename(j,m)
  if(!fs.existsSync(file))return false
  const {record,sha256}=JSON.parse(read(file))
  assert.equal(digest(record),sha256,file)
  assert.deepEqual(record.settings,settings,file)
  assert.equal(record.model,m)
  assert.deepEqual(record.order,order(j))
  const expected=items.slice(j,j+(time?10:1))
  assert.equal(record.rows.length,expected.length)
  for(const [k,r] of record.rows.entries()){
    assert.equal(r.id,expected[k].id)
    assert.equal(r.i,expected[k].i)
    assert.deepEqual(r.boxes,expected[k].candidate.boxes,file)
  }
  return true
}
function save(j,m,records){
  const record={settings,model:m,order:order(j),affinity,rows:records}
  const file=filename(j,m),tmp=file+'.'+process.pid
  fs.writeFileSync(tmp,JSON.stringify({record,sha256:digest(record)})+'\n')
  fs.renameSync(tmp,file)
}
const decode=b=>sharp(b).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
async function worker(name,a,b){
  assert.equal(process.env.SPRINT_SIG,signature,'Changed model or benchmark settings')
  sharp.cache(false);sharp.concurrency(1)
  if(name==='v264'){
    if(backend==='wasm')process.env.TINY_VISION_WASM_ONLY='1'
    else delete process.env.TINY_VISION_WASM_ONLY
  }
  const Model=require(files[name][0]),model=new Model(bytes),errors=[]
  assert(model.kernels)
  if(name==='v264')assert.equal(Boolean(model.kernels.native),backend==='native','Candidate backend mismatch')
  const pool=require(files[name][1]).createPool(bytes,{threads,model,onError:e=>errors.push(e.message)})
  let cells=0,calls=0
  if(threads===1){
    const scan=model.kernels.scan
    model.kernels.scan=function(r,l,...rest){
      calls++;cells+=l.size[0]*l.size[1]
      return scan.call(this,r,l,...rest)
    }
  }
  async function run(data,w,h){
    cells=calls=0
    const cpu=process.cpuUsage(),t=process.hrtime.bigint()
    const boxes=await pool.run(data,w,h)
    const ns=Number(process.hrtime.bigint()-t),used=process.cpuUsage(cpu)
    assert.deepEqual(errors,[])
    return {boxes:structuredClone(boxes),ns,cpuUs:used.user+used.system,
      ...threads===1?{calls,cells}:{}}
  }
  const records=[]
  try{
    if(time){
      const buf=read(path.join(args.train,'000000313762.jpg'))
      assert.equal(sha(buf),'08b2bb2406a8e5527150084e8fa492d163f77d59de3d01279af3baf12d11b18a')
      const {data,info}=await decode(buf)
      await run(data,info.width,info.height)
    }
    for(let j=a;j<b;j++){
      if(!time&&cached(j,name))continue
      const r=items[j],key=String(r.id).padStart(12,'0')
      const buf=read(path.join(r.i>=500?args.fresh:args.fixed,key+'.jpg'))
      assert.equal(sha(buf),r.jpeg,key)
      const {data,info}=await decode(buf)
      assert.equal(info.width,r.w);assert.equal(info.height,r.h)
      assert.equal(sha(data),r.rgba,key)
      const result=await run(data,r.w,r.h)
      assert.deepEqual(result.boxes,r.candidate.boxes,name+' changed output on '+key)
      assert.equal(sha(data),r.rgba,'Input modified on '+key)
      const row={i:r.i,id:r.id,rgba:r.rgba,...result}
      if(time)records.push(row)
      else save(j,name,[row])
    }
  }finally{await pool.close()}
  if(time)save(a,name,records)
}
function master(){
  fs.mkdirSync(dest,{recursive:true})
  for(let j=start;j<end;j+=batch){
    const stop=Math.min(j+batch,end)
    for(const m of order(j)){
      if(time?cached(j,m):items.slice(j,stop).every((_,k)=>cached(j+k,m)))continue
      const child=spawnSync(process.execPath,[...process.execArgv,...process.argv.slice(1)],{
        stdio:'inherit',env:{...process.env,SPRINT_SIG:signature,SPRINT_TASK:[m,j,stop].join(',')}})
      if(child.error)throw child.error
      assert.equal(child.status,0,m+' failed at '+j+' '+child.signal)
      if(time)assert(cached(j,m))
      else for(let k=j;k<stop;k++)assert(cached(k,m))
      console.log(mode,threads,m,j,stop,'exact')
    }
  }
}
if(process.env.SPRINT_TASK){
  const [m,a,b]=process.env.SPRINT_TASK.split(',')
  worker(m,+a,+b).catch(e=>{console.error(e);process.exitCode=1})
}else master()
