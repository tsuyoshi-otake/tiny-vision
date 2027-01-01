// Replay every learned addition from dev against decoded pixels, without
// using test labels or the ground-truth assignment to perform inference.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sharp=require('sharp')
const {original,digest}=require('../wide26/trace.cjs')
const {decode}=require('../wide26/eval.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const {unpack}=require('./codec.cjs')
const {features,load}=require('./features.cjs')
const {order,select,gate,decode:readRank,parse,createDetector}=require('./detector.cjs')
const audit=require('./results/audit.json')
const {selected}=require('./results/dev.json')
async function main(){
 const [manifest,root]=process.argv.slice(2)
 const model=fs.readFileSync(path.join(__dirname,'vision-rerank.bin'))
 const {body,rank,settings}=unpack(model),c=parse(settings)
 const net=createDetector(model),standard=new Release(original)
 const rows=JSON.parse(fs.readFileSync(manifest))
 const ids=new Set(audit.extra.map(e=>e.id))
 const included=rows.filter(row=>ids.has(row.id))
 assert.equal(included.length,ids.size)
 let additions=0
 for(const row of included){
  const {data:p,width:w,height:h}=await decode(row,sharp)
  const {r,e}=load(row,root,selected.key,'dev',digest(body),c.view)
  const featuresFromCache=features(r,e,w,h)
  const expected=select(order(featuresFromCache,readRank(rank)),c)
  const prediction=net.compare(p,w,h)
  assert.deepEqual(prediction.base,standard.run(p,w,h))
  assert.deepEqual(prediction.control,gate(featuresFromCache,c))
  assert.deepEqual(prediction.boxes,expected)
  assert.deepEqual(net.run(p,w,h),expected)
  additions+=expected.length-prediction.control.length
 }
 assert.equal(additions,audit.extra.length)
 console.log(JSON.stringify({photos:included.length,additions,parity:true,sha256:digest(model)}))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
