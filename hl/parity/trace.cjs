// Offline only. Record all potential votes and grid costs before learning any order.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp'),Module=require('node:module')
const [root,out,part='0',parts='1']=process.argv.slice(2)
const file=require.resolve('../../release/tiny-vision-5k-v26.2.js')
const mod=new Module(file)
const source=fs.readFileSync(file,'utf8')
assert.equal(createHash('sha256').update(source).digest('hex'),'3cb097d894dcad32710fa58665c4623449e5f7b23a2daaef4f6aa5304619ebeb')
mod._compile(source
 .replace('function evaluate(i){','function evaluate(i){model.stage=i')
 .replace('if(needsThird(views,base,c))evaluate(3)','evaluate(3);model.votes=views')
 .replace('if(pyramids.has(fine))return pyramids.get(fine)','if(pyramids.has(fine))return pyramids.get(fine);model.pyramid=fine')
 .replace('pyramids.set(fine,streams)','model.pyramid=null;pyramids.set(fine,streams)'),file)
const weights=fs.readFileSync(path.join(__dirname,'../../release/vision-5k-v26.bin'))
const m=new mod.exports(weights)
const k=m.kernels,scan=k.scan
let work
k.scan=function(r,l,nets,observe){
 const [u,v]=l.size
 const n=u*v
 const row=work[m.stage]
 row.cells+=n;row.calls++
 if(m.pyramid!=null){
  row.common+=n
  if(nets[2])row.extra+=n
 }
 return scan.call(this,r,l,nets,observe)
}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 fs.mkdirSync(out,{recursive:true})
 const dev=JSON.parse(fs.readFileSync(path.join(root,'labels.json'))).filter((_,i)=>i%10===0)
 assert.equal(dev.length,180)
 for(let i=+part;i<dev.length;i+=+parts){
  const {id,width:w,height:h}=dev[i],key=String(id).padStart(12,'0')
  const dest=path.join(out,key+'.json')
  const img=fs.readFileSync(path.join(root,'data',key+'.jpg'))
  const jpeg=createHash('sha256').update(img).digest('hex')
  if(fs.existsSync(dest)){assert.equal(JSON.parse(fs.readFileSync(dest)).jpeg,jpeg);continue}
  const p=await sharp(img).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  m.stage=0;m.pyramid=null;m.votes=null
  work=Array.from({length:5},()=>({cells:0,calls:0,common:0,extra:0}))
  const boxes=m.run(p,w,h)
  assert.ok(m.votes||!boxes.length)
  const record={id,jpeg,w,h,work,views:m.votes,boxes}
  fs.writeFileSync(dest+'.tmp',JSON.stringify(record))
  fs.renameSync(dest+'.tmp',dest)
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
