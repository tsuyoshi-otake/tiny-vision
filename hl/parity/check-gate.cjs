// Exercise the unmodified v26.2 consensus, support, area and recovery rules.
// If we skip, no candidate may even reach the expensive image classifier.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const read=name=>fs.readFileSync(path.join(__dirname,name))
const original=read('../../release/tiny-vision-5k-v26.2.js').toString()
const marker='return {decode,run,transformed,support}'
assert.equal(original.split(marker).length,2)
const source=original.replace(marker,()=>read('needs-last.js')+'\n'+read('needs-pair.js')+
 '\nreturn {decode,run,transformed,support,needsLast,needsPair,consensus,add}')
const {decode,needsLast,needsPair,consensus,add}=Function('module',source+'\nreturn photoMix')({})
const c=decode(read('../../release/vision-5k-v26.bin'))
const model={mix:c,accelerate(){assert.fail('Skipped a view while a candidate reached vector()')}}
const person=(x,y,w,h,score)=>({x,y,w,h,score,label:'person'})
const strong=xs=>xs.filter(b=>b.score>=.7)
const finish=(views,base)=>add(consensus(model,null,640,480,views,base),base,views[5],c.recovery)
const streams=()=>Array.from({length:7},()=>[])
const p=person(3,20,40,100,.7),weak={...p,score:-1.4},q={...p,x:125}
const v=streams()
v[0]=[p]
for(const key of ['mask','nms','vote','minimum','protect','align']){
 assert.equal(needsLast(v,[p],{...c,[key]:c[key]-1},1),true,key)
 assert.equal(needsPair(v,[p],{...c,[key]:c[key]-1},1,2),true,key)
}
for(const i of [0,5,6,-1,1.5])assert.equal(needsLast(v,[p],c,i),true)
for(let i=1;i<=4;i++){
 const a=streams()
 a[0]=[p]
 a[5]=[weak]
 assert.equal(needsLast(a,[p],c,i),i!==1,'one weak vote, candidate '+i)
 a[5]=[]
 assert.equal(needsLast(a,[p],c,i),false)
 assert.equal(needsLast(a,[{...p,w:0}],c,i),true)
 a[0]=[{...p,score:2}]
 a[5]=[q]
 a[6]=[q]
 assert.equal(needsLast(a,a[0],c,i),true,'two known votes for unseen candidate')
 a[i]=[q]
 assert.equal(needsLast(a,a[0],c,i),true,'already populated')
}

const pairs=[[1,2],[1,3],[1,4],[2,3],[2,4],[3,4]]
for(const [i,j] of [[1,1],[4,4],[0,2],[2,5],[6,3]])assert.equal(needsPair(v,[p],c,i,j),true)
for(const [i,j] of pairs){
 const a=streams()
 a[0]=[p]
 const ask=()=>needsPair(a,a[0],c,i,j)
 assert.equal(ask(),i!==1,'two unknown primary votes only when neither is view 1')
 a[5]=[weak]
 assert.equal(ask(),true,'one known weak vote')
 a[0]=[{...p,w:0}]
 assert.equal(ask(),true,'invalid primary')
 const primary=person(3,20,13,100,2)
 a[0]=[primary]
 a[5]=[q]
 assert.equal(ask(),true,'unseen candidate with one known strong vote')
 // P=Q=1300. A horizontal offset of 2 gives the exact intersection
 // bound (8Q+3P)/13 = 1100. Both the boundary and its margin must run.
 for(const dx of [2.01,2,2-1e-9,2-.001]){
  a[5]=[{...primary,x:primary.x+dx}]
  assert.equal(ask(),dx>1.999,'pair bound at offset '+dx)
 }
 a[5]=[]
 assert.equal(ask(),false)
 a[i]=[q]
 assert.equal(ask(),true,'first already populated')
 a[i]=[]
 a[j]=[q]
 assert.equal(ask(),true,'second already populated')
}

let seed=0x262cafed
const next=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)
const pick=xs=>xs[Math.floor(next()*xs.length)]
const fresh=()=>person(next()*500,next()*240,8+next()*100,pick([64,99.99,100,175]),pick([.7,1,2]))
function nearby(p){
 const overlap=pick([0,.3,.5,.5,.8,1])
 const side=pick([-1,1]),epsilon=pick([-1e-10,0,0,1e-10])
 const dx=side*(1-overlap)/(1+overlap)+epsilon
 const b={...p,x:p.x+p.w*dx,score:pick([-1.2,.699999,.7,.95,2.2])}
 if(next()<.25){b.w*=.3+next()*1.6;b.h*=.3+next()*1.6;b.y+=next()*30-15}
 if(next()<.01)b.w=0
 return b
}
const skipped=[0,0,0,0],pairSkipped=pairs.map(()=>0),runs=6000
for(let trial=0;trial<runs;trial++){
 const full=streams(),n=pick([0,1,1,1,2,3,4])
 for(let j=0;j<n;j++)full[0].push(fresh())
 const anchors=[...full[0],fresh(),fresh()]
 for(let j=0;j<7;j++){
  const m=pick([0,0,1,1,2,3])
  for(let k=0;k<m;k++){
   const b=nearby(pick(anchors))
   full[j].push(b)
   if(b.w>0&&next()<.3)anchors.push(b)
  }
 }
 const base=strong(full[0])
 for(let i=1;i<=4;i++){
  const partial=full.slice()
  partial[i]=[]
  if(needsLast(partial,base,c,i))continue
  skipped[i-1]++
  assert.deepEqual(finish(partial,base),finish(full,base),'trial '+trial+', view '+i)
 }
 for(const [k,[i,j]] of pairs.entries()){
  const partial=full.slice()
  partial[i]=[]
  partial[j]=[]
  const needed=needsPair(partial,base,c,i,j)
  assert.equal(needed,needsPair(partial,base,c,j,i),'pair order')
  if(needed)continue
  pairSkipped[k]++
  assert.deepEqual(finish(partial,base),finish(full,base),'trial '+trial+', pair '+i+','+j)
 }
}
assert(skipped.every(n=>n>0&&n<runs))
assert(pairSkipped.every(n=>n>0&&n<runs))
console.log(JSON.stringify({runs,decisions:4*runs,skipped,pairDecisions:pairs.length*runs,pairs,pairSkipped}))
