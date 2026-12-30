// From the work directory, run node /path/to/train/scale14/grids.cjs train dev.
// The original photo pixels and frozen grid implementation are used for all policies.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sharp=require('sharp')
const code=fs.readFileSync(path.resolve(__dirname,'../../release/tiny-vision-5k-v13.js'),'utf8')
const {layer,integral}=Function('module',code+';return {layer,integral}')()

async function extract(row){
 const file=fs.existsSync(row.file)?row.file:path.resolve(process.env.PEOPLE_ROOT,row.file)
 const {data,info:{width:w,height:h}}=await sharp(file).toColourspace('srgb').ensureAlpha().raw()
  .toBuffer({resolveWithObject:true})
 assert.deepEqual([w,h],[row.width,row.height])
 const f=integral(data,w,h),grids=[],buf=[]
 for(let s=3.2;s<h/8;s*=1.27){
  const {m,U,V}=layer(f,w,h,s,data,0,0)
  buf.push(m)
  grids.push([s,U,V])
 }
 return {metadata:JSON.stringify({w,h,grids}),pixels:Buffer.concat(buf)}
}

async function main(splits){
 const root=process.env.PEOPLE_ROOT
 if(!root)throw Error('Set PEOPLE_ROOT to the directory containing pose13.json and pose11/dev11.json')
 const files={train:'pose13.json',dev:'pose11/dev11.json'}
 if(!splits.length||!splits.every(s=>Object.hasOwn(files,s)))throw Error('Expected train and/or dev')
 sharp.cache(false)
 sharp.concurrency(1)
 fs.mkdirSync('grids',{recursive:true})
 for(const split of splits){
  const rows=JSON.parse(fs.readFileSync(path.join(root,files[split])))
  for(const [i,r] of rows.entries()){
   const file=path.join('grids',String(r.id))
   if(fs.existsSync(file+'.json')&&fs.existsSync(file+'.bin'))continue
   const {metadata,pixels}=await extract(r)
   fs.writeFileSync(file+'.bin',pixels)
   fs.writeFileSync(file+'.json',metadata)
   if(i%100===0)console.log(split,i+1,'of',rows.length)
  }
 }
}
module.exports=extract
if(require.main===module)main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1})
