'use strict'
const assert=require('node:assert/strict')
const test=require('node:test')
const {compress,maximum,match,report}=require('./proposals24.cjs')

test('one candidate cannot recover two people, even with two qualifying overlaps',()=>{
 const a={x:0,y:0,w:10,h:20},b={...a,x:10}
 const wide={...a,w:20}
 const people=[a,b],both=new Set([0,1])
 const one=compress([wide],people)
 assert.deepEqual(one,[[1,0,1]])
 assert.equal(maximum(one,both),1)
 const two=compress([wide,a],people)
 assert.equal(maximum(two,both),2)
 assert.equal(maximum(two,new Set([0])),1)
 const copies=compress([wide,wide,wide],people)
 assert.deepEqual(copies,[[2,0,1]])
 assert.equal(maximum(copies,both),2)
})

test('a later box can reassign an earlier match only in the optimistic calculation',()=>{
 const gt=[{x:0,y:0,w:10,h:20},{x:10,y:0,w:10,h:20}]
 const boxes=[[0,0,20,20,.9],[10,0,10,20,.8]]
 const ordinary=match(boxes,gt,[])
 assert.deepEqual([...ordinary.hits],[1])
 assert.equal(ordinary.fp,1)
 assert.equal(maximum([[1,0,1],[1,1]],new Set([0,1])),2)
 assert.equal(match(boxes,gt,[gt[1]]).fp,0)
 assert.throws(()=>match(boxes.reverse(),gt,[]))
})

test('matching agrees with exhaustive assignment on every 3 by 3 graph',()=>{
 const choices=[0,1,2]
 function brute(graph,i,mask){
  if(i===3)return 0
  let best=brute(graph,i+1,mask)
  for(const j of graph[i])if(!(mask&(1<<j)))best=Math.max(best,1+brute(graph,i+1,mask|(1<<j)))
  return best
 }
 for(let m=0;m<512;m++){
  const graph=choices.map(i=>choices.filter(j=>m&(1<<(i*3+j))))
  assert.equal(maximum(graph.map(row=>[1,...row]),new Set(choices)),brute(graph,0,0))
 }
})

test('the fixed 200 photos reproduce the detection scores and proposal limits',()=>{
 const rows=require('../results/proposals24.json')
 const summary=report(rows)
 assert(summary.includes('all,794,388,647,388,604,733\n'))
 assert(summary.includes('scored,604,86.4092,79.1612,86\n'))
 assert(summary.includes('81.3836% at 0 FP / 128 FP: 545 / 633'))
 assert.throws(()=>report(rows.slice().reverse()))
})
