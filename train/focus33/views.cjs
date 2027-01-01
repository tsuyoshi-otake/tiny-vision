// Supplemental features for B proposals. View detections never introduce boxes.
'use strict'
const {Model,original}=require('../wide26/trace.cjs')
const {more}=require('../wide26/views.cjs')
const {batch}=require('../wide26/batch.cjs')
function table(mask){
 return [...(mask&1?[100,100,0,32,0]:[]),...(mask&2?[75,125,0,48,1]:[])]
}
function auxiliary(mask){
 const model=mask?new Model(original):null
 return (p,w,h)=>{
  const v=mask?more(model,p,w,h,table(mask)):[]
  return [mask&1?v.shift():[],mask&2?v.shift():[]]
 }
}
function make(){
 const run=auxiliary(3)
 return (r,p)=>JSON.stringify({id:r.id,table:table(3),views:run(p,r.width,r.height)})
}
module.exports={table,auxiliary}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
