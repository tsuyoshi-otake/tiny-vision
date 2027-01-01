// Source is the train2017 subset. Cache records come from the local-only
// mode of ../hybrid/extract.cjs, before any final suppression.
'use strict'
const fs=require('node:fs'),path=require('node:path')
const {proposals}=require('./refine.cjs')
const [source,folder,dest]=process.argv.slice(2)
const labels=JSON.parse(fs.readFileSync(path.join(source,'labels.json')))
const data=[]
for(const flip of [false,true])for(const [i,g] of labels.entries()){
 if(flip&&i%10===0)continue
 const key=String(g.id).padStart(12,'0')
 const r=JSON.parse(fs.readFileSync(path.join(folder,flip?'local-flip':'local',key+'.json')))
 if(r.id!==g.id)throw Error(key)
 const boxes=proposals(r.rows,g.width,g.height)
 for(const b of boxes)delete b.source
 data.push({i,flip,boxes})
}
console.log('frames',data.length,'proposals',data.reduce((s,f)=>s+f.boxes.length,0))
fs.writeFileSync(dest,JSON.stringify(data))
