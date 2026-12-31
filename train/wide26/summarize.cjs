// Keep development diagnostics portable and separate from fixed scores.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest}=require('./trace.cjs')
const root=process.argv[2]
const read=name=>fs.readFileSync(path.join(root,name))
const json=name=>JSON.parse(read(name+'.json'))
const summary=x=>Object.fromEntries(['images','people','tp','fp','fn','bgFP','smallTP','smallWideTP','f1'].map(k=>[k,x[k]]))
const out={trials:{},frozen:'focus',sha256:digest(fs.readFileSync(path.join(__dirname,'vision-5k-wide.bin')))}
for(const name of ['main','control','off','soft','residual','focus']){
 const a=json('dev-'+name),v=json('second-'+name)
 assert.deepEqual(a.selected.baseline,v.selected.baseline)
 assert.deepEqual(a.minHeight32.baseline,v.selected.baseline)
 out.trials[name]={rankSHA256:digest(read('rank-'+name+'.bin')),rankingSettings:a.tested,
  rankingBest:a.bestUnconstrained,rankingBackgroundLimited:{config:a.config,...summary(a.selected.candidate)},
  rankingGainAtLeastTen:{config:a.recovery?.config,metrics:a.recovery?summary(a.recovery.metrics.candidate):null},
  consensusSettings:v.tested,consensus:{config:v.config,...summary(v.selected.candidate)}}
 if(name===out.frozen){
  assert.deepEqual(v.config,require('./settings.json'))
  out.minHeight32=a.minHeight32
  out.selected=v.selected
 }
}
console.log(JSON.stringify(out,null,2))
