// Generate the four finest regular-grid levels from the unmodified v13 net.
// Use the v15 development cache for the original, unadjusted base boxes.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const {sharp,read,dir}=require('../scale14/io.cjs')
const {label,candidates}=require('./gen15.cjs')

async function generate(){
 const rows=read(path.join(dir,'pose11/dev11.json')),base=read('d15atss6.json')
 assert.equal(rows.length,617)
 assert.deepEqual(rows.map(r=>r.id),base.map(r=>r.id))
 const file={tag:'orig',precision:Float64Array,maxAspect:1.35,maxCell:3.2*1.27**3+.00001,
  fd:fs.openSync('fine17.f64','w'),data:[]}
 try{
  for(const [i,r] of rows.entries()){
   const {boxes}=base[i]
   const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   assert.equal(p.length,4*r.width*r.height)
   candidates(file,r,p,boxes,label(r,boxes))
  }
 }finally{fs.closeSync(file.fd)}
 fs.writeFileSync('fine17.json',JSON.stringify(file.data))
}
generate().catch(e=>{console.error(e);process.exitCode=1})
