// Photo inference with one packed model, no extra reference run.
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {createDetector}=require('./detector.cjs')
async function main(){
 const [photo]=process.argv.slice(2)
 if(!photo)throw Error('Usage: node train/joint29/detect.cjs IMAGE')
 const model=fs.readFileSync(path.join(__dirname,'vision-joint.bin'))
 const {data,info}=await sharp(photo).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const {width,height}=info
 const boxes=createDetector(model).run(data,width,height)
 console.log(JSON.stringify({bytes:model.length,width,height,boxes},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
