// Compare all selected records and remaining activation planes, including
// the B grid read by the side head. No rounding tolerance is used.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const Model=require('./tiny-vision-5k-v26.4.js')
const bytes=fs.readFileSync(path.join(__dirname,'../../release/vision-5k-v26.bin'))
const m=new Model(bytes),k=m.kernels
assert(k.native)
const {code}=k
let seed=123456,cases=0,activationValues=0,recordValues=0
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}
const [first,A,B]=[m.person.net,...m.grids].map(n=>k.networks.get(n))
function check(u,v,flat){
 const n=16*u*v+16,mark=k.top
 const work=k.alloc(4*code.scan_size(640,u,v))
 const data=k.floats(work,n)
 for(let i=0;i<n;i++)data[i]=flat?0:((rand()%32768)-16384)/4096
 // This test drives both kernels through the exact same describe_level.
 const w=2*u,h=2*v
 const p=k.alloc(w*h*4),f=k.alloc(4*(w+1)*(h+1))
 const img=k.bytes(p,4*w*h)
 for(let j=0;j<img.length;j++)img[j]=flat?122:rand()>>>24
 code.integral(p,w,h,f)
 const args=[p,f,w,h,u,v,2.25,.5,-.5]
 const lens=[(u-8)*(v-10),(u-8)*(v-14),(u-4)*(v-4),(u-6)*(v-6)]
 for(const nets of [[first,0,0],[A,B,0],[A,B,first],[first,0,A]]){
  const count=code.scan(...args,...nets,work,k.records)
  const ref=lens.map((l,i)=>k.floats(work+i*n*4,l*16).slice())
  const rows=nets.map((_,i)=>k.floats(k.records+4*1080*i,18*(count>>8*i&255)).slice())
  k.floats(work,n*4).fill(NaN)
  code.describe_level(...args,work,work+16*n)
  const actual=k.native(code.memory.buffer,u,v,...nets,work,k.records)
  assert.equal(actual,count)
  for(const [i,want] of ref.entries()){
   const got=k.floats(work+i*n*4,want.length)
   assert.deepEqual(got,want,'plane '+i+' '+u+'x'+v)
   activationValues+=want.length
  }
  for(const [i,want] of rows.entries()){
   assert.deepEqual(k.floats(k.records+4*1080*i,want.length),want)
   recordValues+=want.length
  }
  cases++
 }
 k.top=mark
}
for(let u=9;u<=21;u++)for(let v=15;v<=23;v++)check(u,v,(u+v)%5===0)
for(const u of [31,32,33,65,127,192,211])check(u,u+13,false)
console.log(JSON.stringify({backend:k.native.name,cases,activationValues,recordValues}))
