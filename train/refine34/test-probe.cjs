'use strict'
const assert=require('node:assert/strict')
const test=require('node:test')
const {createProbe}=require('./probe.cjs')
const {Model,original}=require('../wide26/trace.cjs')
const pixels=(w,h)=>Uint8Array.from({length:4*w*h},(_,i)=>(13*i+37*Math.floor(i/31))&255)
const box={x:20,y:10,w:24,h:64}

test('a candidate can be scored in any image order without stale image or crop integrals',()=>{
 const run=createProbe(),p=pixels(80,96),probe=run(p,80,96)
 const initial=probe(box),other=probe({...box,x:0,w:40})
 assert.notEqual(initial[5],other[5])
 const blank=run(new Uint8Array(p.length),80,96)
 const empty=blank(box)
 assert.notDeepEqual(initial,empty)
 assert.deepEqual(probe(box),initial)
 assert.deepEqual(blank(box),empty)
 p.fill(0)
 assert.deepEqual(run(p,80,96)(box),empty)
})

test('the nominal crop preserves all RGB pixels and the centred network response',()=>{
 // Its inverse mapping sends pixel centres to the same pixel centres.
 const w=65,h=95,p=pixels(w,h)
 const b={x:w/2-30*.37,y:h/2-30,w:60*.37,h:60}
 const actual=createProbe()(p,w,h)(b)
 const model=new Model(original),k=model.kernels
 const r={w,h,pixels:k.alloc(p.length),integral:k.alloc(4*(w+1)*(h+1)+16)}
 k.bytes(r.pixels,p.length).set(p)
 const grids=k.scan(r,{s:5,ox:3,oy:2,size:[13,19]},[...model.grids,model.person.net])
 let total=0
 for(const z of grids){
  const ids=[6,7,8,11,12,13,16,17,18]
  const scores=Array.from({length:25},(_,i)=>ids.includes(z[i*18+5])?z[i*18]:-Infinity)
  total+=Math.max(...scores)
 }
 assert.equal(actual[5],Math.max(-5,Math.min(5,total/3)))
})

test('very small images, partial boxes and wide boxes yield six finite values',()=>{
 const run=createProbe()
 for(const [w,h] of [[1,1],[1,20],[30,1],[17,31],[1280,720]]){
  const probe=run(pixels(w,h),w,h)
  for(const b of [box,{x:-2,y:-2,w:6,h:5},{x:0,y:0,w,h},{x:w-1,y:h-1,w:1,h:1}]){
   const values=probe(b)
   assert.equal(values.length,6)
   assert(values.every(x=>Number.isFinite(x)&&Math.abs(x)<=5))
   assert(values[3]>=0&&values[3]<=1)
  }
  assert.throws(()=>probe({...box,h:0}))
 }
 assert.throws(()=>run(pixels(4,4),5,5))
})
