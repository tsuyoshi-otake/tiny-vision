// node train/wide26/detect.cjs input.jpg
'use strict'
const fs=require('node:fs'),path=require('node:path')
const {createDetector}=require('./detector.cjs')
async function main(){
 const file=process.argv[2]
 if(!file)throw Error('Specify one image file')
 const {info,data}=await require('sharp')(file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const model=createDetector(fs.readFileSync(path.join(__dirname,'vision-5k-wide.bin')))
 console.log(JSON.stringify(model.compare(data,info.width,info.height),null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
