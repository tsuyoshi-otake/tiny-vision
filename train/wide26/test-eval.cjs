'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const {score,summarize,paired,fixed,decode,dual,sameBoxes}=require('./eval.cjs')

// Saved reference outputs only. Tests never run the candidate on fixed images.
test('pose11 reference counts on the three frozen ledgers',()=>{
 const all={}
 for(const split of ['val8','check8','bgtest8']){
  const rows=fixed(split,'.'),saved=require('../../results/v25.3-'+split+'.json').rows
  assert.equal(rows.length,saved.length)
  all[split]=rows.map((r,i)=>{
   assert.equal(r.id,saved[i].id??Number(saved[i].key.slice(split.length)))
   return score(r,saved[i].boxes)
  })
 }
 const v=summarize(all.val8),b=summarize(all.bgtest8),c=summarize([...all.val8,...all.check8])
 assert.deepEqual([v.people,v.tp,v.fp,v.fn,v.smallWide,v.smallWideTP],[794,388,128,406,97,5])
 assert.deepEqual([c.people,c.tp,c.fp,c.fn,c.small,c.smallTP,c.smallWide,c.smallWideTP],
  [1992,938,319,1054,739,190,257,16])
 assert.deepEqual([b.backgrounds,b.bgWithFP,b.bgFP],[150,52,83])
})
test('score-order matching, last GT wins ties, one-to-one and ignored boxes',()=>{
 const row={gt:[[0,0,20,40],[0,0,40,40]],ignore:[[80,0,10,40]]}
 const tie=score(row,[[0,0,20,40,.1],[0,0,20,40,.2],[80,0,10,40,.8],[80,0,50,40,.4]])
 assert.deepEqual([tie.tp,tie.fp,tie.ignored],[2,1,1])
 const equal=score({gt:[[0,0,16,40],[0,0,36,40]],ignore:[]},[[0,0,24,40,.8]])
 assert.equal(equal.smallWideTP,1)
 const match=score({gt:[[0,0,16,40],[0,0,40,40]],ignore:[]},[[0,0,26,40,.8],[0,0,40,40,.9]])
 assert.equal(match.tp,2)
 assert.throws(()=>score({gt:[],ignore:[]},[[0,0,20,40,NaN]]),/score/)
})
test('paired bootstrap is deterministic and reports percentage points',()=>{
 const g={gt:[[0,0,40,40]],ignore:[]}
 const miss=score(g,[]),hit=score(g,[[0,0,40,40,.7]])
 assert.deepEqual(paired([miss],[hit],100).paired95Points,[100,100])
 assert.deepEqual(paired([hit,miss],[hit,miss],100).paired95Points,[0,0])
 const p=paired([hit,miss],[hit,hit],100)
 assert.equal(p.deltaF1Points,100*(1-2/3))
 assert.deepEqual(p,paired([hit,miss],[hit,hit],100))
})
test('second pass retains all baseline boxes and admits only distinct small extras',()=>{
 const base=[{x:0,y:0,w:20,h:60,score:.8}],a={...base[0],x:70,score:1.2}
 const more=[{...a,score:.7},a,{...a,x:110,h:75},{...a,x:5}]
 assert.deepEqual(dual(base,more),[...base,a])
 assert.equal(base.length,1)
})
test('digest mismatch rejects an image before decoding',async()=>{
 await assert.rejects(decode({file:__filename,sha256:'bad'}),/SHA-256 mismatch/)
})
test('saved arrays and detector objects compare by geometry, score and order',()=>{
 const a=[{x:1,y:2,w:3,h:4,score:5,label:'person'}]
 assert(sameBoxes(a,[[1,2,3,4,5]]))
 assert(!sameBoxes(a,[[1,2,3,4,5.1]]))
 assert(!sameBoxes(a,[]))
})
