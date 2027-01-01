'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {createSearch,schedule}=require('./expand.cjs')
const {createHash}=require('node:crypto'),assert=require('node:assert/strict')
const [src,dir,which='dev',lane0='0',stride0='1',custom='{}']=process.argv.slice(2)
const stride=+stride0,lane=+lane0,raw=fs.readFileSync(path.join(src,'labels.json'))
assert.equal(createHash('sha256').update(raw).digest('hex'),'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076')
const labels=JSON.parse(raw),cfg={...schedule,...JSON.parse(custom)}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 fs.mkdirSync(dir,{recursive:true})
 const model=createSearch(cfg),meta=[],sums={}
 const file=path.join(dir,which+lane)
 const fd=fs.openSync(file+'.bin','w')
 try{
  for(let j=lane;j<2*labels.length;j+=stride){
   const i=j%labels.length,g=labels[i],flip=j>=labels.length
   if((flip&&i%10===0)||(which==='dev'&&i%10!==0)||(which==='train'&&i%10===0))continue
   const p=await sharp(path.join(src,'data',String(g.id).padStart(12,'0')+'.jpg')).flop(flip)
     .toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const stats={scans:0,cells:0,inputCells:0}
   const t=process.hrtime.bigint()
   const {rows,hl}=await model.gather(p,g.width,g.height,stats)
   stats.elapsed=Number(process.hrtime.bigint()-t)
   for(const [k,v] of Object.entries(stats))sums[k]=(sums[k]||0)+v
   const data=new Float32Array(210*rows.length)
   rows.forEach((r,z)=>{
    const o=z*210
    data.set(r.box,o)
    data.set(r.x,o+4)
    data[o+208]=i;data[o+209]=+flip
   })
   fs.writeSync(fd,new Uint8Array(data.buffer))
   meta.push({i,flip,hl,stats})
   if(!(meta.length%100))console.log(which,lane,meta.length,Math.round(sums.elapsed/meta.length/1e5)/10)
  }
 }finally{fs.closeSync(fd);await model.close()}
 fs.writeFileSync(file+'.json',JSON.stringify({cfg,meta}))
 console.log(which,lane,meta.length,Object.fromEntries(Object.entries(sums).map(([k,v])=>[k,+(v/meta.length/(/Ns|elapsed/.test(k)?1e6:1)).toFixed(3)])))
}
main().catch(err=>{console.error(err);process.exitCode=1})
