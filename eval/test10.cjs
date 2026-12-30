'use strict'
const assert = require('node:assert/strict')
const {test} = require('node:test')
const {match, summarize, options} = require('./run10.cjs')

test('IoU 0.50 inclusive, later ground truth wins ties, duplicate counts as FP', () => {
  const gt=[[0,0,20,20],[20,0,20,20]]
  const p=[[0,0,40,20,1],[0,0,20,20,.9]]
  assert.deepEqual(match({gt,ignore:[]}, [...p,p[1]]), {tp:2,fp:1,ignored:0,n:2})
  assert.equal(match({gt,ignore:[]}, [[0,0,9.99,20,1]]).tp,0)
})
test('Match order follows model output. Evaluate ignore only after matching targets', () => {
  const gt=[[0,0,20,20],[20,0,20,20]]
  const p=[[0,0,40,20,.9],[20,0,20,20,1]]
  assert.equal(match({gt,ignore:[]}, p).tp,1)
  assert.equal(match({gt,ignore:[]}, [...p].reverse()).tp,2)
  assert.deepEqual(match({gt,ignore:[gt[1]]}, p), {tp:1,fp:0,ignored:1,n:2})
})
test('Micro F1, background positives, and paired bootstrap on whole photos', () => {
  const a=[0,0,8,8], b=[10,0,8,8], d=[...a,1], e=[...b,.8]
  const rows = [
    {id:10,set:'check10',gt:[a,b],ignore:[]},
    {id:20,set:'check10',gt:[a],ignore:[]},
    {id:30,set:'bgtest10',gt:[],ignore:[]}
  ]
  const pred=[{id:10,v9:[d],v10:[d,e]},{id:20,v9:[d,e],v10:[d]},{id:30,v9:[],v10:[d,e]}]
  const report=summarize(rows,pred)
  assert.equal(report.check10.v9.F1,2/3)
  assert.equal(report.check10.v10.F1,1)
  assert.deepEqual(report.bgtest10.v10,{images:1,positive:1,boxes:2})
  assert.deepEqual(report.paired95.delta,[1 - 2/3,1 - 2/3])
  const identical=summarize(rows,pred.map(r=>({...r,v10:r.v9})))
  assert.deepEqual(identical.paired95.delta,[0,0])
  assert.throws(()=>summarize(rows,[pred[1],pred[0],pred[2]]))
})
test('Reject invalid inputs and shards', () => {
  assert.throws(()=>match({gt:[],ignore:[]},[[1,2,3,4,NaN]]))
  const args=['--models','a','b','c','d','--out','out','--parts','3']
  assert.throws(()=>options([...args,'--part','3']))
  assert.throws(()=>options([...args,'--part','-1']))
  assert.equal(options([...args,'--part','2']).part,2)
  assert.throws(()=>options([...args,'--threshold','0']))
})

test('Supplementary is independently scored and never pooled', () => {
  const gt=[[0,0,4,8]], a={id:1,set:'check10',gt,ignore:[]}
  const b={id:2,set:'supplement10',gt,ignore:[]}
  const pred=[a,b].map(({id})=>({id,v9:[],v10:[[0,0,4,8,1]]}))
  assert.throws(()=>summarize([a,b],pred))
  assert.throws(()=>summarize([a,b],pred,true))
  const report=summarize([b],[pred[1]],true)
  assert.deepEqual(Object.keys(report),['supplement10','deltaF1','paired95'])
  assert.equal(report.supplement10.v10.F1,1)
  assert.equal(report.supplement10.v9.F1,0)
  assert.deepEqual(report.paired95.delta,[1,1])
  const args=['--models','a','b','c','d','--out','out']
  assert.equal(options([...args,'--supplementary']).supplement,true)
  assert.equal(options([...args]).supplement,false)
})
