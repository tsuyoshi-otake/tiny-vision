// Replay wide26's original development features and the additional B rule.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const {load}=require('../wide26/replay.cjs')
const {select}=require('../wide26/detector.cjs')
const {paired,score}=require('../wide26/eval.cjs')
const {readMix,add}=require('./mix.cjs')
const [model,file,folder,peaks]=process.argv.slice(2)
const cfg=readMix(fs.readFileSync(model))
const rows=JSON.parse(fs.readFileSync(file))
assert.equal(rows.length,617)
const base=[],old=[],mixed=[]
for(const row of rows){
 const data=load(folder,row,cfg.c)
 const g=JSON.parse(fs.readFileSync(path.join(peaks,row.id+'.bin')))
 assert.equal(g.id,row.id)
 const orig=select(data.ranked,cfg.c)
 base.push(score(row,data.base))
 old.push(score(row,orig))
 mixed.push(score(row,add(orig,data.base,g.legacy,cfg)))
}
console.log(JSON.stringify({vsBase:paired(base,mixed),vsWide:paired(old,mixed)},null,2))
