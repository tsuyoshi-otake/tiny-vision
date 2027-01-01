'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const {measure,summarize}=require('./eval.cjs')
const box=(x,score=1)=>({x,y:40,w:30,h:85,score})
function sample(){
 const [a,b,c,d,e,f,g]=[0,60,120,180,240,300,360].map(x=>box(x))
 const row={id:11,gt:[a,b,c,d,e],ignore:[g]}
 // One release TP was dropped by verification and restored by the ranker.
 const out={base:[a],prior:[b],boxes:[b,...[a,c,d,f,g].map((p,j)=>box(p.x,-1.1-.1*j))],
  control:[b],noProbe:[b],legacy:[b,c],side:[a,c,d]}
 return {row,out}
}
test('separate restored release hits, prior detections, missed people and ignored additions',()=>{
 const {row,out}=sample()
 const r=summarize([measure(row,out)])
 assert.deepEqual(r.ranker,{boxes:5,tp:3,fp:1,ignored:1,
  byCoverage:{both:1,onlyNew:2,onlyLegacy:0,neither:0}})
 assert.deepEqual(r.coverage.onlyNew,{missed:1,matchedPrior:0,matchedByRanker:1,matchedFinal:1})
 assert.equal(r.coverage.both.matchedByRanker,1)
 assert.equal(r.coverage.onlyLegacy.matchedPrior,1)
 assert.equal(r.coverage.neither.matchedFinal,0)
 assert.equal(r.ablations.prior.baseline.tp,1)
 assert.equal(r.ablations.noProbe.changedImages,1)
})
test('a candidate covering two annotations only earns one true positive',()=>{
 const row={id:12,gt:[box(0),box(3)],ignore:[]}
 const boxes=[box(2,-1.5)]
 const r=summarize([measure(row,{base:[],prior:[],control:[],legacy:[],side:boxes,boxes,noProbe:boxes})])
 assert.equal(r.coverage.onlyNew.missed,2)
 assert.equal(r.coverage.onlyNew.matchedByRanker,1)
 assert.equal(r.ranker.tp,1)
 assert.equal(r.ablations.noProbe.changedImages,0)
})
test('reject a changed prefix or scores outside the ranker range',()=>{
 const {row,out}=sample()
 assert.throws(()=>measure(row,{...out,prior:[box(30)]}),/displaced/)
 assert.throws(()=>measure(row,{...out,boxes:[...out.prior,box(120,-1)]}))
})
test('fixed ledger tuples and manifest rectangles produce identical coverage attribution',()=>{
 const {row,out}=sample()
 const fixed={...row,gt:row.gt.map(b=>[b.x,b.y,b.w,b.h,10]),ignore:row.ignore.map(b=>[b.x,b.y,b.w,b.h])}
 const expected=measure(row,out)
 assert.equal(expected.coverage.both.missed,1)
 assert.deepEqual(measure(fixed,out),expected)
})
