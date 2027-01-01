// Use the trained detector directly, without evaluating a reference model.
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {createDetector}=require('./detector.cjs')
async function main(){
 const [photo,file=path.join(__dirname,'vision-full.bin')]=process.argv.slice(2)
 if(!photo)throw Error('Usage: node train/full30/detect.cjs IMAGE [MODEL]')
 const model=fs.readFileSync(file)
 const detector=createDetector(model)
 const {data,info}=await sharp(photo).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const {width,height}=info
 const boxes=detector.run(data,width,height)
 console.log(JSON.stringify({bytes:model.length,width,height,boxes},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
