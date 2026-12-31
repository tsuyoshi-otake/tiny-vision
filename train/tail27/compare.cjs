// Interleave the detectors on the same sample. File IO and decoding
// are excluded from each timer, as are all replay checks.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const assert=require('node:assert/strict')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const {load}=require('./features.cjs')
const {rank,select,createDetector,unpack}=require('./detector.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const previous=require('../wide26/detector.cjs')
async function main(){
 const [manifest,folder,n='16',includeMix]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest)),count=Number(n)
 assert(rows.length===617&&Number.isInteger(count)&&count>=4&&count<=617)
 const read=file=>fs.readFileSync(path.join(__dirname,file))
 const wide=read('../wide26/vision-5k-wide.bin'),full=read('vision-tail.bin'),lite=read('vision-lite.bin')
 const cfg=unpack(full),small=unpack(lite)
 const variants={standard:new Release(original),wide26:previous.createDetector(wide),
   tail27:createDetector(full),lite27:createDetector(lite)}
 const ids={standard:digest(original),wide26:digest(wide),tail27:digest(full),lite27:digest(lite)}
 if(includeMix==='--mix'){
  const combo=read('vision-mix.bin')
  variants.mix27=createDetector(combo)
  ids.mix27=digest(combo)
 }
 const names=Object.keys(variants)
 const ms=Object.fromEntries(names.map(n=>[n,[]]))
 for(let i=-1;i<count;i++){
  const row=rows[i<0?rows.length-1:Math.floor(i*rows.length/count)]
  const {data,width,height}=await decode(row)
  const output={}
  for(let j=0;j<names.length;j++){
   const name=names[(i+j+names.length)%names.length]
   const start=performance.now()
   output[name]=variants[name].run(data,width,height)
   const elapsed=performance.now()-start
   if(i>=0)ms[name].push(elapsed)
  }
  const grid=load(folder,row,cfg.hash)
  const r=rank(grid,cfg)
  if(variants.mix27){
   const {add,readMix}=require('./mix.cjs')
   const expected=add(output.wide26,r.base,r.old,readMix(read('vision-mix.bin')))
   assert(sameBoxes(output.mix27,expected),'Mixed detector '+row.id)
  }
  assert(sameBoxes(output.standard,r.base),'Baseline '+row.id)
  assert(sameBoxes(output.tail27,select(r,cfg)),'Replay '+row.id)
  assert(sameBoxes(output.lite27,select(r,small)),'Control '+row.id)
 }
 const timing={}
 for(const [k,t] of Object.entries(ms)){
  t.sort((a,b)=>a-b)
  timing[k]={mean:t.reduce((a,b)=>a+b,0)/count,median:(t[Math.floor((count-1)/2)]+t[Math.floor(count/2)])/2}
 }
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,images:count,warmup:1,
  parity:true,sha256:ids,
  milliseconds:timing},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
