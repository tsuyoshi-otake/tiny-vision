// Reproduce the selected experiment from its training outputs and dev cache.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {pack,compact,unpack}=require('./detector.cjs')
const {evaluate,prepare,summary}=require('./replay.cjs')
const {digest}=require('../wide26/trace.cjs')
const {paired}=require('../wide26/eval.cjs')
const [manifest,cache,out]=process.argv.slice(2)
const settings=require('./settings.json')
const read=key=>fs.readFileSync(path.join(cache,key))
const data=pack(read('5.bin'),read('rank-5.bin'),settings)
const lite=compact(settings)
const c=unpack(data)
assert.deepEqual(pack(data.subarray(4809,4929),data.subarray(4929,4989),c),data)
const rows=JSON.parse(fs.readFileSync(manifest))
assert.equal(rows.length,617)
const {coverage,images}=prepare(rows,path.join(cache,'dev'),c)
const base=images.map(i=>i.baseline)
const both=evaluate(images,c)
const old=evaluate(images,unpack(lite))
const direct=evaluate(images,{...c,verify:false})
const verify=evaluate(images,{...c,minimum:Infinity,peers:255})
const results={hash:digest(data),compact:digest(lite),coverage,
 original:summary(base),compactOnly:summary(old),verificationOnly:summary(verify),
 bothAdditions:summary(direct),full:summary(both),
 vsBase:paired(base,both),vsCompact:paired(old,both)}
fs.mkdirSync(out,{recursive:true})
fs.writeFileSync(path.join(out,'vision-tail.bin'),data)
fs.writeFileSync(path.join(out,'vision-lite.bin'),lite)
console.log(JSON.stringify(results,null,2))
