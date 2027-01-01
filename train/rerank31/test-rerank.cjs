'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const path=require('node:path'),fs=require('node:fs')
const {decode,parse,encode,order,select,gate,createDetector}=require('./detector.cjs')
const {features,DIM,table}=require('./features.cjs')
const {unpack}=require('./codec.cjs')
const {grid}=require('./choose.cjs')
const {compare}=require('./eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const model=fs.readFileSync(path.join(__dirname,'vision-rerank.bin'))
const dev=require('./results/dev.json')
const b=(x,score=1)=>({x,y:20,w:20,h:50,score,label:'person'})
test('selected training outputs exactly match the stored body and ranking weights',()=>{
 const {body,settings,rank}=unpack(model)
 assert.equal(digest(model),dev.selected.sha256)
 assert.equal(digest(body),dev.training.body)
 assert.equal(digest(rank),dev.training.rankers[dev.selected.method].sha256)
 assert.deepEqual(parse(settings),dev.selected.best.params)
})
test('all parameter settings are reversible without collisions',()=>{
 const values=new Set()
 for(let v=0;v<4;v++)for(const p of grid(v))for(let k=0;k<4;k++){
  const c={...p,minimum:k},bits=encode(c)
  assert.deepEqual(parse(bits),c)
  values.add(bits.readUInt32LE())
 }
 assert.equal(values.size*6,dev.trials)
 assert.throws(()=>parse(Buffer.alloc(4)))
 assert.throws(()=>table(4))
})
test('signed low nibble first, three scales and signed intercept',()=>{
 const r=Buffer.alloc(32,0x78)
 r.set([116,128,140],27)
 r.writeInt16LE(-384,30)
 const {coef,bias}=decode(r)
 assert.equal(bias,-1.5)
 assert.equal(coef.length,DIM)
 for(const [i,v] of coef.entries())assert.equal(v,(i%2?7:-8)*2**(Math.floor(i/18)-1))
})
test('existing hits have priority over both kinds of additions',()=>{
 const base=[b(0),b(35),b(70)],legacy=[b(100,0),b(101,.1),b(35,9)]
 const c={...grid(0).next().value,peers:3,minimum:2}
 const control=gate({base,legacy},c)
 assert.deepEqual(control.map(t=>t.x),[0,35,70,101])
 const ranked=[100,160,159,190,230].map((x,i)=>({b:b(x),src:i===3?4:0,
  overlap:0,prob:i===4?.01:.99-i*.1}))
 const boxes=select({base,legacy,ranked},c)
 assert.deepEqual(boxes.slice(0,4),control)
 assert.deepEqual(boxes.map(t=>t.x),[0,35,70,101,160])
 assert(boxes[4].score<boxes[3].score&&boxes[3].score<boxes[0].score)
 assert.deepEqual(select({base:base.slice(0,1),legacy,ranked},c),base.slice(0,1))
 const row={id:1,gt:[...base,b(101),b(160)],ignore:[]}
 assert.equal(compare(row,base,control,boxes).trial.tp,5)
 assert.throws(()=>compare(row,base,control,boxes.slice(1)))
})
test('supplemental A and B proposals can be admitted without a primary proposal',()=>{
 const base=[b(0)],shared={original:base,legacy:[],base,views:[]}
 const obs=features(shared,{initial:[],peaks:[[b(40)],[b(90)]]},200,160)
 assert.equal(obs.items.length,2)
 for(const item of obs.items)assert(item.x.length===DIM&&item.x.every(Number.isFinite))
 const sorted=order(obs,{coef:Array(DIM).fill(0),bias:0})
 const cfg=grid(0).next().value
 assert.deepEqual(select(sorted,cfg).map(t=>t.x),[0,40,90])
 assert.deepEqual(select(sorted,{...cfg,mask:1}),base)
})
test('photo path preserves the original output, including when the second pass is skipped',()=>{
 const p=Uint8Array.from({length:144*132*4},(_,i)=>i%4===3?255:(i*137)&255)
 const release=new Release(original),det=createDetector(model)
 const found=det.compare(p,144,132)
 assert.deepEqual(release.run(p,144,132),found.base)
 assert.deepEqual(det.run(p,144,132),found.boxes)
 assert.deepEqual(found.boxes.slice(0,found.base.length),found.base)
})

test('expanded-only comparison changes only the calibrated coefficients and source mask',()=>{
 const control=fs.readFileSync(path.join(__dirname,'vision-expanded-only.bin'))
 const result=require('./results/specialist.json')
 const a=unpack(model),z=unpack(control)
 assert.equal(digest(control),result.expandedModel)
 assert.equal(digest(z.rank),result.training.sha256)
 assert.deepEqual(a.body,z.body)
 assert.deepEqual(parse(z.settings),{...parse(a.settings),mask:7})
 assert.notDeepEqual(a.rank,z.rank)
})
