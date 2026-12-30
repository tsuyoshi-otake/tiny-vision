// Load frozen distributions for comparisons. Only the v11 module ships in the demo.
const fs=require('node:fs')
const read=file=>fs.readFileSync(file)
module.exports=function load(tag){
 if(tag==='v7'){
  const files=['ref/detector.js','mask/mask.js','car/car.js','portrait/portrait.js','track/track.js','ref/runtime-v8.js']
  const Legacy=Function('module',files.map(read).join('\n')+';return TinyVision')()
  return new Legacy(read('ref/vision-3k-v7.bin'))
 }
 const version={strict:'v8',v8:'v8',v11:'v11',v11fast:'v11',v11wide:'v11',v11plus:'v11'}[tag]
 if(!version)throw Error('Unknown model '+tag)
 const Model=require('../release/tiny-vision-3k-'+version+'.js')
 const file=tag==='v11wide'?'ref/vision-3k-v11.0.bin':'release/vision-3k-'+version+'.bin'
 return new Model(read(file))
}
