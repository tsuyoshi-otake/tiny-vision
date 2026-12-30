'use strict'
// Reuse the v13 base cache to skip every photo that already had a detection.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=process.env.TV_ROOT||path.resolve(__dirname,'../..')
const {read,dir,sharp}=require(root+'/train/scale14/io.cjs')
const TinyVision=require(root+'/release/tiny-vision-5k-v22.js')
const model=new TinyVision(fs.readFileSync(root+'/release/vision-5k-v22.bin'))
const rows=read(path.join(dir,'pose11/dev11.json')),base=read('d15atss6.json')
async function main(){
 assert.equal(rows.length,617)
 assert.deepEqual(rows.map(r=>r.id),base.map(r=>r.id))
 const out=[]
 for(const [i,r] of rows.entries()){
  const normalOnly=[]
  if(!base[i].boxes.length){
   const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const found=model.person.detect(p,r.width,r.height,.7,64,false,model.coverage,(b,z)=>{
    assert(Number.isFinite(z))
    normalOnly.push([b.x,b.y,b.w,b.h,z])
   })
   assert.equal(found.length,0)
  }
  out.push({id:r.id,normalOnly})
 }
 fs.writeFileSync('empty22.json',JSON.stringify(out))
}
main().catch(e=>{console.error(e);process.exitCode=1})
