'use strict'
// Commands from the repo root. One process per check range, one file per
// photo. Time the same 90 inputs in alternating order in a separate run.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const mode=process.argv[2],time=mode==='time'
assert(['time','check'].includes(mode))
const defaults={start:'0',end:time?'90':'540',threads:'1',backend:time?'native':'wasm',
 fixed:'../data',fresh:'../fresh263/data',train:'../trainset/data',out:'/tmp/exp265',pass:'0'}
const args=parseArgs({args:process.argv.slice(3),options:Object.fromEntries(
 Object.entries(defaults).map(([k,v])=>[k,{type:'string',default:v}]))}).values
const start=+args.start,end=+args.end,threads=+args.threads,pass=+args.pass
assert([start,end,threads,pass].every(Number.isSafeInteger))
assert(start>=0&&end>start&&end<=(time?90:540)&&[0,1].includes(pass))
assert([1,8].includes(threads)&&(time||threads===1))
const {backend}=args
assert(['wasm','native','avx2'].includes(backend))
process.env.TINY_VISION_WASM_ONLY=backend==='wasm'?'1':'0'
process.env.TINY_VISION_AVX2_ONLY=backend==='avx2'?'1':'0'
sharp.cache(false);sharp.concurrency(1)
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=f=>fs.readFileSync(path.resolve(__dirname,f))
const ledger=read('../parity/results/outputs.jsonl.gz')
assert.equal(sha(ledger),'939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97')
const photos=require('node:zlib').gunzipSync(ledger).toString().trim().split('\n').slice(1)
 .map(line=>JSON.parse(line).row).filter(r=>!time||r.v262)
assert.equal(photos.length,time?90:540)
const dir=path.join(args.out,[mode,backend,threads,pass].join('-'))
fs.mkdirSync(dir,{recursive:true})
const failures=[]
function create(old){
 const js=old?'../sprint/tiny-vision-5k-v26.4.js':'./tiny-vision-5k-v26.5.js'
 const file=old?'../../release/vision-5k-v26.bin':'vision-5k-v26.5.bin'
 const pool=old?'../sprint/photo-pool.cjs':'./photo-pool.cjs'
 const bytes=read(file),model=new (require(js))(bytes)
 assert(model.kernels)
 const name=model.kernels.native?.name??'wasm'
 assert(backend==='wasm'?name==='wasm':backend==='avx2'?name==='scan256':name.startsWith('scan'))
 const native=name==='wasm'?null:sha(read(old?'../sprint/conv.node':'conv.node'))
 const engine=require(pool).createPool(bytes,{model,threads,onError:e=>failures.push(e.message)})
 let cells=0,calls=0
 if(threads===1){
  const scan=model.kernels.scan
  model.kernels.scan=function(r,l,...rest){
   calls++;cells+=l.size[0]*l.size[1]
   return scan.call(this,r,l,...rest)
  }
 }
 return {close:engine.close, config:{name,native,js:sha(read(js)),model:sha(bytes),pool:sha(read(pool))},
  async run(input){
   const {data,info:{width,height}}=input
   calls=cells=0
   const cpu=process.cpuUsage(),t=process.hrtime.bigint()
   const boxes=await engine.run(data,width,height)
   const ns=Number(process.hrtime.bigint()-t),u=process.cpuUsage(cpu)
   assert.deepEqual(failures,[])
   return {boxes,ns,cpuUs:u.user+u.system,...threads===1?{calls,cells}:{}}
  }}
}
async function decode(r){
 const file=path.join(!r?args.train:r.i<500?args.fixed:args.fresh,String(r?.id??313762).padStart(12,'0')+'.jpg')
 const buf=fs.readFileSync(file)
 assert.equal(sha(buf),r?.jpeg??'08b2bb2406a8e5527150084e8fa492d163f77d59de3d01279af3baf12d11b18a')
 const input=await sharp(buf).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 if(r){
  assert.equal(sha(input.data),r.rgba)
  assert.equal(input.info.width,r.w);assert.equal(input.info.height,r.h)
 }
 return input
}
async function main(){
 const models=time?{v264:create(true),v265:create(false)}:{v265:create(false)}
 try{
  if(time){
   assert.equal(models.v264.config.native,models.v265.config.native)
   assert.equal(models.v264.config.name,models.v265.config.name)
  }
  const settings={mode,backend,threads,pass,ledger:sha(ledger),script:sha(read('photos.cjs')),
   node:process.version,sharp:sharp.versions.sharp,cpu:require('node:os').cpus()[0].model.trim(),
   cpus:time?fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]:null,
   models:Object.fromEntries(Object.entries(models).map(([n,m])=>[n,m.config]))}
  console.log(JSON.stringify(settings))
  if(time){
   const img=await decode(null)
   for(let k=0;k<2;k++)for(const m of Object.values(models))await m.run(img)
  }
  for(let i=start;i<end;i++){
   const f=path.join(dir,i+'.json'),r=photos[i]
   const order=Object.keys(models)
   if((i+pass)%2)order.reverse()
   const identity={id:r.id,i:r.i,rgba:r.rgba,order,settings}
   if(fs.existsSync(f)){
    const prior=JSON.parse(fs.readFileSync(f))
    assert.deepEqual(prior.identity,identity)
    for(const n of order)assert.deepEqual(prior.results[n].boxes,r.candidate.boxes)
    continue
   }
   const data=await decode(r),results={}
   for(const name of order){
    const v=results[name]=await models[name].run(data)
    assert.deepEqual(v.boxes,r.candidate.boxes,name+' failed on '+r.id)
    assert.equal(sha(data.data),r.rgba)
   }
   if(time&&threads===1){
    assert.equal(results.v264.cells,results.v265.cells)
    assert.equal(results.v264.calls,results.v265.calls)
   }
   fs.writeFileSync(f+'.tmp',JSON.stringify({identity,results})+'\n')
   fs.renameSync(f+'.tmp',f)
   if(i%10===9||i===end-1)console.log(i+1,'exact')
  }
 }finally{for(const m of Object.values(models))await m.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
