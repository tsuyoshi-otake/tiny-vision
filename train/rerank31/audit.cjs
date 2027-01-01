// Post-freeze diagnostic using dev labels only. Identify which gates
// remove newly covered people, and separate coverage from actual matches.
'use strict'
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {maximum}=require('../tail27/ceiling.cjs')
const {hits}=require('../joint29/eval.cjs')
const {features,load}=require('./features.cjs')
const {unpack}=require('./codec.cjs')
const {order,select,gate,decode,parse}=require('./detector.cjs')
const read=f=>JSON.parse(fs.readFileSync(f))
const matches=(row,b)=>hits(row,b,score(row,b))

function audit(rows,root,previous,model){
 assert.equal(rows.length,617)
 const dev=read(path.join(__dirname,'results/dev.json'))
 assert.equal(dev.selected.sha256,digest(model))
 const {body,rank,settings}=unpack(model)
 const c=parse(settings),params=decode(rank)
 const key=dev.selected.key,hash=digest(body)
 const counts={release:[],legacy:[],learned:[],noMinimum:[],zeroUpdates:[],noUpdatesNoView:[]}
 const fresh={total:0,scenes:0,geometry:0,score:0,matched:0,matchedWithoutMinimum:0}
 const possible={all:0,inScenes:0,geometry:0,aboveFloor:0}
 const histogram=[0,0,0,0]
 const extra=[]
 let ran=0
 for(const row of rows){
  const {id,width:w,height:h}=row
  const {r,e}=load(row,root,key,'dev',hash,c.view)
  const zero=read(path.join(previous,'frozen',id+'.bin'))
  assert(zero.id===id&&zero.mode==='frozen')
  const prepared=(ref,cnn)=>order(features(ref,cnn,w,h),params)
  const a=prepared(r,e),base=a.base,old=gate(a,c),out=select(a,c)
  const relaxed=select(a,{...c,minimum:0})
  const ablation=select(prepared(r,zero),c)
  const noView=select(prepared({...r,views:[]},zero),c)
  const variants={release:base,legacy:old,learned:out,noMinimum:relaxed,
                  zeroUpdates:ablation,noUpdatesNoView:noView}
  for(const [name,boxes] of Object.entries(variants))counts[name].push(score(row,boxes))
  const known=matches(row,base),preserved=matches(row,old),found=matches(row,out),free=matches(row,relaxed)
  const all=a.ranked.filter(t=>c.mask&(1<<t.src))
  const active=base.length>=c.minimum
  ran+=active
  const valid=active?all.filter(t=>t.overlap<c.overlap/100&&old.every(q=>api.iou(t.b,q)<c.nms/100)):[]
  const high=valid.filter(t=>t.prob>=c.floor/100)
  const missed=row.gt.filter((g,i)=>!preserved.has(i))
  for(const [k,v] of Object.entries({all,inScenes:active?all:[],geometry:valid,aboveFloor:high})){
   possible[k]+=maximum(missed,v.map(t=>t.b))
  }
  const raw=g=>g.initial.concat(...g.peaks)
  const before=raw(zero),after=raw(e)
  for(const [i,g] of row.gt.entries()){
   const have=b=>api.iou(b,g)>=.5
   if(known.has(i)||before.some(have)||!after.some(have))continue
   histogram[Math.min(base.length,3)]++
   fresh.total++
   fresh.scenes+=active
   fresh.geometry+=valid.some(t=>t.src<3&&have(t.b))
   fresh.score+=high.some(t=>t.src<3&&have(t.b))
   fresh.matched+=found.has(i)
   fresh.matchedWithoutMinimum+=free.has(i)
  }
  for(let j=old.length;j<out.length;j++){
   const b=out[j]
   const t=high.find(t=>['x','y','w','h'].every(k=>t.b[k]===b[k])&&t.prob-2===b.score)
   assert(t)
   const delta=score(row,out.slice(0,j+1)).tp-score(row,out.slice(0,j)).tp
   extra.push({id,source:['primary','A','B','release','legacy','view'][t.src],tp:delta})
  }
 }
 const metrics=Object.fromEntries(Object.entries(counts).map(([k,a])=>[k,summarize(a)]))
 for(const [a,b] of [['release','baseline'],['legacy','control'],['learned','candidate']]){
  assert.deepEqual(metrics[a],dev.metrics[b])
 }
 const old=metrics.legacy
 assert.equal(extra.reduce((n,e)=>n+e.tp,0),metrics.learned.tp-old.tp)
 const need=Math.ceil(13*(old.people+old.fp)/27)-old.tp
 return {sha256:digest(model),ran,oldTPNeededFor65:need,possible,fresh,histogram,extra,metrics}
}
if(require.main===module){
 const [manifest,root,previous,model]=process.argv.slice(2)
 console.log(JSON.stringify(audit(read(manifest),root,previous,fs.readFileSync(model)),null,2))
}
