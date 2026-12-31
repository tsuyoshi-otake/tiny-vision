// node train/tail27/detect.cjs IMAGE [tail|lite|mix]
'use strict'
const fs=require('node:fs'),path=require('node:path')
const {createDetector}=require('./detector.cjs')
async function main(){
 const [input,mode='tail']=process.argv.slice(2)
 if(!input||!['tail','lite','mix'].includes(mode))throw Error('Expected IMAGE [tail|lite|mix]')
 const bytes=fs.readFileSync(path.join(__dirname,'vision-'+mode+'.bin'))
 const detector=createDetector(bytes)
 const {data,info:{width,height}}=await require('sharp')(input).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const {base,boxes}=detector.compare(data,width,height)
 console.log(JSON.stringify({mode,bytes:bytes.length,width,height,base,boxes},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
