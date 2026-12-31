// Replay or run a P28S model. No side convolution or transformed view.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {api,original,digest}=require('../wide26/trace.cjs')
const {score,paired}=require('../wide26/eval.cjs')
const {tap}=require('../tail27/tap.cjs')
const {extract}=require('../tail27/grid.cjs')
const {select}=require('../tail27/detector.cjs')
const {powers}=require('./power.cjs')

function unpackSparse(bytes){
 const b=Buffer.from(bytes)
 assert.equal(b.length,5000,'Invalid model length')
 assert.equal(crc32(b.subarray(0,-4)),b.readUInt32LE(4996),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original)&&b.toString('latin1',4805,4809)==='P28S')
 const coef=Array.from({length:172},(_,i)=>b.readInt8(4809+i)*2**((b[i<30?4981:4982]-128)/12))
 const bias=b.readFloatLE(4983)
 const shifts=b.subarray(4987,4991)
 const [counts,legacy,limit,cut,minScore]=b.subarray(4991,4996)
 assert(Number.isFinite(bias)&&shifts.every(s=>s<95))
 assert(cut>0&&cut<=200&&limit>0&&limit<=100)
 const t=Array.from({length:95},(_,k)=>powers(32+k))
 const projections=[]
 for(let i=0;i<4;i+=2)for(let k=0;k<71;k++){
  const row=new Float32Array(30)
  row.set(t[k]);row.set(t[(k+shifts[i])%95],10);row.set(t[(k+shifts[i+1])%95],20)
  projections.push(row)
 }
 return {coef,bias,projections,peers:counts>>4,minimum:counts&15,legacy,limit,
         floor:cut/2,minScore:-minScore/10,overlap:36}
}

function features(b,base,original,width,height){
 const {x,y,w,h,score:s}=b,cx=x+w/2,cy=y+h/2
 let near=0,above=0,total=0,close=0,strong=0,rank=0,aligned=0
 for(const a of base){
  const dx=(a.x+a.w/2-cx)/h,dy=(a.y+a.h/2-cy)/h,dh=Math.log(a.h/h)
  near=Math.max(near,api.iou(a,b))
  const z=Math.exp(-5*dh*dh-12*dy*dy)
  above+=Math.exp(-5*dx*dx-5*dh*dh)*(dy<0)
  aligned=Math.max(aligned,z);close=Math.max(close,z*Math.exp(-dx*dx))
  total+=z;strong=Math.max(strong,a.score);rank+=a.score>s
 }
 let best=0,match=0,support=0,count=0
 for(const a of original){
  const u=api.iou(a,b)
  if(u>best){best=u;match=a.score}
  count+=u>.25
  support=Math.max(support,u/(1+Math.exp(-a.score)))
 }
 const v=[(s+2)/2,Math.log(w/h/.41),Math.log(h/130),Math.log(h/height/.32),
  cy/height*2-1,Math.abs(cx/width-.5)*2,Math.min(1,Math.min(x,width-x-w)/w),
  Math.min(1,y/h),Math.min(1,(height-y-h)/h),1,
  Math.log1p(base.length),near*3,Math.log1p(above),aligned,close,Math.log1p(total),
  strong/3,rank/(base.length+1),count/2,support*2,best,(s+1.5)/2,b.patch/3,b.q/3,
  b.peak,b.mass-1.6,best*match,+(near===0),+(base.length===0),+(s>-1)]
 return Float32Array.from(v,v=>Math.max(-2,Math.min(2,v)))
}

function probability(x,c){
 let z=c.bias
 for(let i=0;i<30;i++)z+=x[i]*c.coef[i]
 for(let j=0;j<c.projections.length;j++){
  let u=0
  const weights=c.projections[j]
  for(let i=0;i<30;i++)u+=x[i]*weights[i]
  z+=c.coef[30+j]*Math.min(5,Math.abs(Math.fround(u)))
 }
 return 1/(1+Math.exp(-z))
}

function replaySparse({original,legacy},w,h,c){
 const base=original.filter(b=>b.score>=.7)
 const old=legacy.slice().sort((a,b)=>b.score-a.score)
 const control=select({base,old,items:[]},{...c,minimum:Infinity})
 const items=[]
 if(base.length>=c.minimum)for(const b of old){
  if(b.score<c.minScore)break
  if(control.some(a=>api.iou(a,b)>=.36))continue
  const p=probability(features(b,base,original,w,h),c)
  if(p>=c.floor/100)items.push({b,p})
 }
 items.sort((a,b)=>b.p-a.p)
 return {base,control,boxes:items.length?select({base,old,items},c):control}
}

function createSparse(bytes){
 const c=unpackSparse(bytes),engine=tap()
 function compare(p,w,h){
  return replaySparse(extract(engine,p,w,h,[],c),w,h,c)
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={createSparse,unpackSparse,replaySparse,features,probability}

if(require.main===module){
 const [manifest,folder,file]=process.argv.slice(2)
 const bytes=fs.readFileSync(file),c=unpackSparse(bytes)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819,'Expected dev11 manifest')
 const base=[],control=[],trial=[]
 for(const row of rows){
  const g=JSON.parse(fs.readFileSync(path.join(folder,row.id+'.bin')))
  assert.equal(g.id,row.id)
  const r=replaySparse(g,row.width,row.height,c)
  base.push(score(row,r.base));control.push(score(row,r.control));trial.push(score(row,r.boxes))
 }
 console.log(JSON.stringify({sha256:digest(bytes),packedBytes:bytes.length,
  vsBase:paired(base,trial),vsCompact:paired(control,trial)},null,2))
}
