// Use exactly the frozen v13 layer extractor used for the v14 training windows.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=process.env.TV_ROOT||path.resolve(__dirname,'../..')
const load=require('node:module').createRequire(path.resolve(root,'package.json'))
const extract=load('./train/scale14/grids.cjs'),sharp=load('sharp')

async function main(){
 const rows=JSON.parse(fs.readFileSync(path.join(process.env.PEOPLE_ROOT,'more.json')))
 const ids=require('./batches.json').flat()
 assert.deepEqual(rows.map(r=>r.id).sort(),ids.sort())
 sharp.cache(false)
 sharp.concurrency(1)
 fs.mkdirSync('extra/grids',{recursive:true})
 for(const [i,r] of rows.entries()){
  const file=path.join('extra/grids',String(r.id))
  const {metadata,pixels}=await extract(r)
  fs.writeFileSync(file+'.bin',pixels)
  fs.writeFileSync(file+'.json',metadata)
  if(i%100===0)console.log('grids',i+1,'of',rows.length)
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
