// Run the three other frozen modes after timing. No changes to the primary mode.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp')
const {createHybrid}=require('./hybrid.cjs'),{defaultMode}=require('./rank.json')
const load=file=>JSON.parse(fs.readFileSync(file))
const hash=data=>createHash('sha256').update(data).digest('hex')
const [fixed,fresh4,fresh5,output,lane='0',stride='1']=process.argv.slice(2)
async function main(){
 sharp.concurrency(1);sharp.cache(false)
 const modes=['coarse','local','hybrid','rescue'].filter(m=>m!==defaultMode)
 const engines=modes.map(mode=>createHybrid({mode}))
 try{
  for(const [name,dir] of [['fixed',fixed],['fresh',path.join(fresh4,'data')],['unseen',path.join(fresh5,'data')]]){
   const ledger=load(path.join(output,'bench',name+'.json'))
   for(const [file,sha] of Object.entries(ledger.settings.candidate))
    assert.equal(hash(fs.readFileSync(path.join(__dirname,file))),sha)
   const dest=path.join(output,name,'ablation')
   fs.mkdirSync(dest,{recursive:true})
   for(let i=+lane;i<ledger.rows.length;i+=+stride){
    const {id,jpeg,rgba,prediction}=ledger.rows[i]
    const key=String(id).padStart(12,'0')
    const raw=fs.readFileSync(path.join(dir,key+'.jpg'))
    assert.equal(hash(raw),jpeg)
    const {data,info}=await sharp(raw).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
    assert.equal(hash(data),rgba)
    const measured=fs.readFileSync(path.join(output,name,'hybrid',key+'.json'))
    assert.equal(hash(measured),prediction)
    const out={id,rgba,[defaultMode]:JSON.parse(measured).boxes}
    for(const [j,engine] of engines.entries()){
     out[modes[j]]=await engine.run(data,info.width,info.height)
     assert.equal(hash(data),rgba)
    }
    fs.writeFileSync(path.join(dest,key+'.json'),JSON.stringify(out))
   }
  }
 }finally{for(const engine of engines)await engine.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
