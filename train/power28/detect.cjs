// From the repository root: node train/power28/detect.cjs IMAGE [power|sparse]
'use strict'
const fs=require('node:fs'),path=require('node:path')
const {createDetector}=require('./detector.cjs')
async function main(){
 const [image,mode='power']=process.argv.slice(2)
 if(!image||!['power','sparse'].includes(mode))throw Error('Expected IMAGE [power|sparse]')
 const bytes=fs.readFileSync(path.join(__dirname,'vision-'+mode+'.bin'))
 const {data,info}=await require('sharp')(image).toColourspace('srgb').ensureAlpha().raw()
  .toBuffer({resolveWithObject:true})
 const {width,height}=info
 const boxes=createDetector(bytes).run(data,width,height)
 console.log(JSON.stringify({mode,bytes:bytes.length,width,height,boxes},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
