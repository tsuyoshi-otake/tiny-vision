// Follow-up timings of the two already frozen alternatives. Call after ablate.sh.
// taskset -c 0-7 node hl/hybrid/timing.cjs FIXED FRESH4 FRESH5 OUT > OUT/timing.json
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp')
const {createHybrid}=require('./hybrid.cjs')
const {createPool}=require('../../photo-pool.cjs')
const TinyVision=require('../../release/tiny-vision-5k-v26.2.js')
const load=p=>JSON.parse(fs.readFileSync(p))
const hash=data=>createHash('sha256').update(data).digest('hex')
const [fixed,fresh4,fresh5,out]=process.argv.slice(2)
const weights=fs.readFileSync(path.join(__dirname,'../../release/vision-5k-v26.bin'))
function summarize(rows){
 const item={images:rows.length}
 for(const mode of ['v262','local','hybrid']){
  const t=rows.map(r=>r.ns[mode]).sort((a,b)=>a-b),n=t.length
  const totalMs=t.reduce((a,b)=>a+b,0)/1e6
  item[mode]={meanMs:totalMs/n,totalMs,medianMs:(t[(n-1)>>1]+t[n>>1])/2e6,p95Ms:t[Math.ceil(.95*n)-1]/1e6}
  if(mode!=='v262')item[mode].speedup=item.v262.totalMs/totalMs
 }
 return item
}
async function measure(name,dir){
 const ledger=load(path.join(out,'bench',name+'.json')),live=name==='unseen'
 for(const [file,sha] of Object.entries(ledger.settings.candidate))assert.equal(hash(fs.readFileSync(path.join(__dirname,file))),sha)
 assert.equal(ledger.settings.weights,hash(weights))
 assert.equal(ledger.settings.js,hash(fs.readFileSync(path.join(__dirname,'../../release/tiny-vision-5k-v26.2.js'))))
 assert.equal(ledger.settings.pool,hash(fs.readFileSync(path.join(__dirname,'../../photo-pool.cjs'))))
 const rows=[],batch=live?25:50
 const orders=live?[['v262','local','hybrid'],['local','hybrid','v262'],['hybrid','v262','local']]:[['local','hybrid'],['hybrid','local']]
 for(let start=0;start<ledger.rows.length;start+=batch){
  const errors=[]
  const runners={local:createHybrid({mode:'local'}),hybrid:createHybrid({mode:'hybrid'})}
  if(live)runners.v262=createPool(weights,{threads:8,model:new TinyVision(weights),onError:e=>errors.push(e.message)})
  try{
   for(const {i,id,jpeg,rgba,ns} of ledger.rows.slice(start,start+batch)){
    const key=String(id).padStart(12,'0')
    const jpg=fs.readFileSync(path.join(dir,key+'.jpg'))
    assert.equal(hash(jpg),jpeg)
    const {data,info}=await sharp(jpg).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
    assert.equal(hash(data),rgba)
    const expected=load(path.join(out,name,'ablation',key+'.json'))
    assert.equal(expected.rgba,rgba)
    expected.v262=load(path.join(out,name,'base',key+'.json')).boxes
    const row={id,order:orders[i%orders.length],ns:{v262:ns.v262}}
    for(let pass=i===start?0:1;pass<2;pass++)for(const m of row.order){
     const t=process.hrtime.bigint()
     const b=await runners[m].run(data,info.width,info.height)
     row.ns[m]=Number(process.hrtime.bigint()-t)
     assert.deepEqual(errors,[])
     assert.deepEqual(b,expected[m],m+' inference mismatch for '+id)
     assert.equal(hash(data),rgba)
    }
    rows.push(row)
   }
  }finally{for(const r of Object.values(runners))await r.close()}
  console.error(name,rows.length)
 }
 return {archivedV262:!live,batch,summary:summarize(rows),rows}
}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 const affinity=fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1]
 assert.equal(affinity,'0-7')
 const result={script:hash(fs.readFileSync(__filename)),node:process.version,affinity,workers:8,defaultMode:'rescue',results:{}}
 for(const [name,dir] of [['fixed',fixed],['fresh',path.join(fresh4,'data')],['unseen',path.join(fresh5,'data')]]){
  const rec=await measure(name,dir)
  console.error(name,JSON.stringify(rec.summary))
  result.results[name]=rec
 }
 result.combined=summarize(Object.values(result.results).flatMap(e=>e.rows))
 console.log(JSON.stringify(result))
}
main().catch(e=>{console.error(e);process.exitCode=1})
