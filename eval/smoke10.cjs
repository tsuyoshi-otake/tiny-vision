'use strict'
const assert = require('node:assert/strict')
const sharp = require('sharp')
const fs = require('node:fs')
const path = require('node:path')
const {createHash}=require('node:crypto')
const {main,modelInfo}=require('./run10.cjs')
const dir=fs.mkdtempSync(__dirname+'/mock-')
const release=path.resolve(__dirname,fs.existsSync(path.resolve(__dirname,'../release'))?'../release':'../pages/release')
process.env.PEOPLE_ROOT=dir
async function run(){
  const paths=[release+'/tiny-vision-3k-v9.js',release+'/vision-3k-v9.bin',dir+'/b.cjs',dir+'/v10.bin']
  const fake='module.exports=class{constructor(){this.person=this.mask=this.car=this.portrait=this.tracker={}}reset(){}run(p,w,h,opts){require("assert").deepStrictEqual(opts,{masks:false});return '
  fs.writeFileSync(paths[2],fake+'[{x:1,y:1,w:2,h:2,label:"person",score:1}]}}')
  const old=fs.readFileSync(paths[1])
  fs.writeFileSync(paths[3],Buffer.alloc(3071))
  assert.throws(()=>modelInfo(paths),/outside budget/)
  fs.writeFileSync(paths[3],Buffer.alloc(3070))
  assert.throws(()=>modelInfo(paths),/weights changed/)
  fs.writeFileSync(paths[3],Buffer.concat([Buffer.alloc(3070-old.length),old]))
  const base=await sharp(Buffer.alloc(4*4*3),{raw:{width:4,height:4,channels:3}}).jpeg().toBuffer()
  let id=0
  for(let [set,count] of [['check10',85],['bgtest10',150],['supplement10',500]]){
    let rows=[]
    for(let i=0;i<count;i++){
      id++
      const data=Buffer.concat([base,Buffer.from(String(id))])
      const file=dir+'/'+id+'.jpg'
      fs.writeFileSync(file,data)
      rows.push({id,license:count===500?1:4,width:4,height:4,file,sha256:createHash('sha256').update(data).digest('hex'),gt:count===150?[]:[{x:1,y:1,w:2,h:2}],ignore:[]})
    }
    fs.writeFileSync(dir+'/'+set+'.json',JSON.stringify(rows))
  }
  const go=(supplement,mode,part=0)=>main({mode,part,parts:3,out:dir+'/'+supplement,paths,supplement})
  for(const s of [false,true])await go(s,'freeze')
  for(const s of [false,true]){
    await go(s,'run',0)
    await assert.rejects(go(s,'aggregate'),/Missing image pair/)
    await go(s,'run',1);await go(s,'run',2)
    await go(s,'run',0)
    await go(s,'aggregate');await go(s,'audit')
    const report=JSON.parse(fs.readFileSync(dir+'/'+s+'/summary.json'))
    const k=s?'supplement10':'check10'
    assert.equal(report[k].v9.F1,0);assert.equal(report[k].v10.F1,1)
    assert.equal(report[k].v9.images,s?500:85)
    if(s)assert(!report.bgtest10&&!report.check10)
    else assert.equal(report.bgtest10.v10.positive,150)
  }
  fs.appendFileSync(paths[2],'\n')
  await assert.rejects(go(false,'run',0),/Frozen file differs/)
  console.log('Synthetic primary and supplementary tests passed',process.resourceUsage().maxRSS+' KB')
}
run().finally(()=>fs.rmSync(dir,{recursive:true,force:true}))
