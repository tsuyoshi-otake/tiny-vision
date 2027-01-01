// Independent CPU copies of the synchronous full v26.2 detector, one image at a time per worker.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp')
const T=require('../release/tiny-vision-5k-v26.2.js')
const hash=buf=>createHash('sha256').update(buf).digest('hex')
const read=f=>fs.readFileSync(path.join(__dirname,'..',f))
const bytes=read('release/vision-5k-v26.bin')
const ref=JSON.parse(read('results/coco26.2.json'))
assert.equal(hash(bytes),ref.settings.weights)
assert.equal(hash(read('release/tiny-vision-5k-v26.2.js')),ref.settings.js[1])
const net=new T(bytes)
assert(net.kernels)
const [dir,dest,part='0',n='1',fresh]=process.argv.slice(2)
const info=JSON.parse(read('results/pose11-boxes.json'))
const items=fresh?JSON.parse(fs.readFileSync(fresh)):info.val8.concat(info.check8)
const digests=new Map()
if(!fresh)for(const set of ['val8','check8'])for(const line of read('corpus/'+set+'.csv').toString().trim().split(/\r?\n/).slice(1)){
 const [id,sha]=line.split(',')
 digests.set(+id,sha)
}
async function run(){
 sharp.concurrency(1);sharp.cache(false);fs.mkdirSync(dest,{recursive:true})
 let done=0
 for(let i=Number(part);i<items.length;i+=Number(n)){
  const {id,height}=items[i],key=String(id).padStart(12,'0'),out=path.join(dest,key+'.json')
  const buf=fs.readFileSync(path.join(dir,key+'.jpg'))
  if(!fresh)assert.equal(hash(buf),digests.get(+id))
  if(fs.existsSync(out)){assert.equal(JSON.parse(fs.readFileSync(out)).jpeg,hash(buf));continue}
  const {data,info:{width:w,height:h}}=await sharp(buf).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert.equal(h,height)
  if(!done)net.run(data,w,h)
  const cpu=process.threadCpuUsage(),start=process.hrtime.bigint()
  const boxes=net.run(data,w,h)
  const ns=Number(process.hrtime.bigint()-start),used=process.threadCpuUsage(cpu)
  const record={id,w,h,jpeg:hash(buf),rgba:hash(data),ns,cpuUs:used.user+used.system,boxes}
  fs.writeFileSync(out+'.tmp',JSON.stringify(record))
  fs.renameSync(out+'.tmp',out)
  if(++done%20===0||done===1)console.log(part,done,i,Date.now())
 }
}
run().catch(e=>{console.error(e);process.exitCode=1})

