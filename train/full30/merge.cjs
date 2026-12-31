// Concatenate float32 rows in fit.json order so worker scheduling cannot
// change the order seen by the optimizer. No file header.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const {stride}=require('./sample.cjs')
function merge(manifest,folder,output){
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,1117)
 assert.equal(new Set(rows.map(r=>r.id)).size,rows.length)
 assert.equal(rows.reduce((n,r)=>n+r.gt.length,0),4869)
 const hash=createHash('sha256'),fd=fs.openSync(output,'wx')
 let positives=0,hard=0,background=0
 try{
  for(const {id} of rows){
   const file=fs.readFileSync(path.join(folder,id+'.bin'))
   assert.equal(file.length%(stride*4),0)
   const data=new Float32Array(file.buffer,file.byteOffset,file.length/4)
   for(let i=0;i<data.length;i+=stride){
    assert(data[i]>=0&&data[i]<=1)
    if(data[i])positives++
    else if(data[i+7])hard++
    else background++
   }
   for(let i=0;i<data.length;i++)assert(Number.isFinite(data[i]))
   hash.update(file)
   fs.writeFileSync(fd,file)
  }
 }finally{fs.closeSync(fd)}
 return {images:rows.length,stride,patches:positives+hard+background,positives,hard,background,sha256:hash.digest('hex')}
}
module.exports={merge}
if(require.main===module)console.log(JSON.stringify(merge(...process.argv.slice(2))))
