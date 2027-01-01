// Keep only one 8-worker pool resident, as in v26.4's timing protocol.
// Two passes swap order for each ten-photo block; fresh process per model.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawnSync}=require('node:child_process')
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=p=>fs.readFileSync(path.join(__dirname,p))
const [fixed,fresh,train,transport='plain']=process.argv.slice(2)
assert(['plain','shared'].includes(transport))
const ledger=read('../parity/results/outputs.jsonl.gz')
assert.equal(sha(ledger),'939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97')
const items=require('node:zlib').gunzipSync(ledger).toString().trim().split('\n')
 .slice(1).map(s=>JSON.parse(s).row).filter(r=>r.v262)
const paths=[
 ['../sprint/tiny-vision-5k-v26.4.js','../../release/vision-5k-v26.bin','../sprint/photo-pool.cjs','../sprint/conv.node'],
 ['./tiny-vision-5k-v26.5.js','vision-5k-v26.5.bin',transport==='shared'?'./shared-pool.cjs':'./photo-pool.cjs','conv.node']
]
async function run(i,start){
 const sharp=require('sharp')
 sharp.cache(false);sharp.concurrency(1)
 const [js,bin,pool]=paths[i],bytes=read(bin),errors=[]
 const model=new(require(js))(bytes)
 const name=model.kernels.native.name
 const engine=require(pool).createPool(bytes,{model,threads:8,onError:e=>errors.push(e.message)})
 const rows=[]
 try{
  for(const r of [null,...items.slice(start,start+10)]){
   const jpg=fs.readFileSync(path.join(!r?train:r.i<500?fixed:fresh,String(r?.id??313762).padStart(12,'0')+'.jpg'))
   assert.equal(sha(jpg),r?.jpeg??'08b2bb2406a8e5527150084e8fa492d163f77d59de3d01279af3baf12d11b18a')
   const {data,info}=await sharp(jpg).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   if(r)assert.equal(sha(data),r.rgba)
   const t=process.hrtime.bigint()
   const boxes=await engine.run(data,info.width,info.height)
   const ns=Number(process.hrtime.bigint()-t)
   assert.deepEqual(errors,[])
   if(r){
    assert.deepEqual(boxes,r.candidate.boxes)
    rows.push({id:r.id,ns,boxes:sha(JSON.stringify(boxes))})
   }
  }
 }finally{await engine.close()}
 console.log(JSON.stringify({i,start,name,rows}))
}
function main(){
 const hashes=paths.map(arr=>arr.map(f=>sha(read(f))))
 assert.equal(hashes[0][3],hashes[1][3])
 const groups=[],sums=[0,0]
 for(let pass=0;pass<2;pass++)for(let j=0;j<9;j++){
  const order=(pass+j)%2?[1,0]:[0,1]
  for(const i of order){
   const ch=spawnSync(process.execPath,[...process.execArgv,...process.argv.slice(1)],{
    env:{...process.env,PACKED_GROUP:[i,j*10].join(',')},encoding:'utf8',stdio:['ignore','pipe','inherit']})
   assert.equal(ch.status,0,ch.signal||'child process failed')
   const group=JSON.parse(ch.stdout)
   assert.equal(group.rows.length,10)
   assert.equal(group.name,groups[0]?.name??group.name)
   groups.push({pass,...group})
   sums[i]+=group.rows.reduce((s,r)=>s+r.ns,0)
  }
  console.error('pass',pass,'group',j,'exact')
 }
 const meanMs=sums.map(t=>t/180/1e6)
 console.log(JSON.stringify({hashes,node:process.version,cpu:require('node:os').cpus()[0].model.trim(),
  affinity:fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1],
  ledger:sha(ledger),warmup:313762,threads:8,meanMs,change:sums[1]/sums[0]-1,groups},null,2))
}
if(process.env.PACKED_GROUP)run(...process.env.PACKED_GROUP.split(',').map(Number)).catch(e=>{console.error(e);process.exitCode=1})
else main()
