'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),sharp=require('sharp')
const Model=require('..'),Old=require('../release/tiny-vision-5k-v26.0.js')
const {measure}=require('../bench/work261.cjs')
const bytes=fs.readFileSync('release/vision-5k-v26.bin')
const c=new Model(bytes).mix
const source=file=>fs.readFileSync('person/'+file+'.js','utf8')
const iou=Function(source('grid')+';return iou')()
const needsThird=Function('iou',source('mix26').replace('return {decode,run,transformed,support}',
 'return needsThird')+';return photoMix')(iou)
const box=(x,w=40,score=2)=>({x,y:20,w,h:100,score})

test('a weak primary requires the missing view only if it can swing the vote',()=>{
 const p=box(0,40,1),weak=box(0,20,-.1)
 const inputs=[[p],[],[],[],[],[],[]]
 assert.equal(needsThird(inputs,[p],c),false)
 inputs[2].push(weak,weak)
 assert.equal(iou(weak,p),.5)
 assert.equal(needsThird(inputs,[p],c),true)
 inputs[5].push(weak)
 assert.equal(needsThird(inputs,[p],c),false)
 assert.equal(needsThird(inputs,[p],{...c,vote:49}),true)
 assert.equal(needsThird(inputs,[p],{...c,nms:31}),true)
 assert.equal(needsThird(inputs,[p],{...c,mask:63}),true)
})

test('never skip two possible votes, including IoU .5 and just below suppression',()=>{
 const p=box(0,30-1e-8),a=box(0,50),b=box(50,50),target=box(0,100)
 assert(iou(target,p)<.3&&iou(target,a)===.5&&iou(target,b)===.5)
 assert(needsThird([[p],[a],[b],[],[],[],[]],[p],c))
 assert(!needsThird([[p],[p],[p],[],[p],[],[]],[p],c))
 const outside=box(1000,-300),visible=box(80)
 assert(needsThird([[p,outside],[visible],[visible],[],[],[],[]],[p,outside],c))
 // Generate actual witnesses instead of using the pruning formula as an oracle.
 let seed=261,checked=0
 const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32)
 for(let i=0;i<20000;i++){
  const sample=()=>({x:random()*60,y:random()*40,w:20+random()*100,h:40+random()*120,score:.7})
  const x=sample(),p=sample()
  const similar=()=>({...x,x:x.x+(.5-random())*x.w/2,y:x.y+(.5-random())*x.h/2,
                        w:x.w*(.7+.6*random()),h:x.h*(.7+.6*random())})
  const a=similar(),b=similar()
  if(iou(x,p)>=.3||iou(x,a)<.5||iou(x,b)<.5)continue
  p.score=3
  assert(needsThird([[p],[a],[],[],[b],[],[]],[p],c))
  checked++
 }
 assert(checked>1000)
})

test('a redundant transform is omitted, cache lifetime is one call, empty photos never dispatch',async t=>{
 const net=new Model(bytes)
 if(!net.kernels)return t.skip('requires SIMD')
 const {data,info:{width,height}}=await sharp('samples/rain.webp').resize({width:320})
  .ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const args=[data,width,height]
 const old=measure(Old,bytes,args),serial=measure(Model,bytes,args)
 const parallel=await measure(Model,bytes,args,{},true)
 assert.deepEqual(serial.boxes,old.boxes)
 assert.deepEqual(parallel.boxes,old.boxes)
 assert(serial.products<parallel.products&&parallel.products<old.products)
 assert(serial.scans<parallel.scans&&parallel.scans<old.scans)
 assert.deepEqual(net.run(...args),old.boxes)
 data.fill(0)
 let called=false
 assert.deepEqual(await net.runPhoto(...args,()=>{called=true}),[])
 assert.equal(called,false)
 await assert.rejects(net.runPhoto(data,1,2,()=>[]),/Invalid input/)
 assert.throws(()=>net.photoView(...args,1),/Invalid photo worker request/)
})
