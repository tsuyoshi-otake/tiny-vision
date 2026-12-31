// Pin each comparison to its own distribution. A strict preset changes
// the final score cutoff, not the weights or the image passes.
const fs=require('node:fs')
const read=file=>fs.readFileSync(file)
const strict=new Map([['strict','v8'],['v11wide1.2','v11wide'],['v11plus1.2','v11plus'],['v121.2','v12'],['v131.2','v13'],['v141.2','v14'],['v151.2','v15'],['v161.2','v16'],['v171.2','v17'],['v181.2','v18'],['v191.2','v19'],['v201.2','v20'],['v211.2','v21'],['v221.2','v22'],['v231.2','v23'],['v241.2','v24'],['v251.2','v25']])
// Experimental head bonuses run with the same person classifier.
const ablation=new Map([['v14off',[0,80,2]],['v14strong',[65,0,3]]])
// v25.3 runs the v25 weights and presets on the SIMD engine.
const engine=tag=>tag.startsWith('v25.3')?'5k-v25.3':null
function preset(tag='v25'){
 tag=tag.replace(/^v25\.3/,'v25')
 const video=tag==='v22fast'||tag==='v23fast'||tag==='v24fast'||tag==='v25fast'
 const source=video?tag.slice(0,3):tag==='v25support'||tag==='v25off'?'v25':tag==='v24support'||tag==='v24off'?'v24':tag==='v23support'||tag==='v23off'?'v23':tag==='v22support'||tag==='v22off'?'v22':tag==='v21support'?'v21':ablation.has(tag)?'v14':strict.get(tag)||tag
 const options={threshold:strict.has(tag)?1.2:.7,minHeight:64,fast:video||source==='v11fast',
  extended:!video&&['v11wide','v11plus','v12','v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source)}
 if(tag==='v21support'||tag==='v22support'||tag==='v23support'||tag==='v24support'||tag==='v25support')options.verify='support'
 if(tag==='v22off'||tag==='v23off'||tag==='v24off'||tag==='v25off')options.verify=false
 return {source,options}
}
module.exports=function load(tag='v25'){
 const {source}=preset(tag)
 if(source==='v7'){
  const files=['ref/detector.js','mask/mask.js','car/car.js','portrait/portrait.js','track/track.js','ref/runtime-v8.js']
  const Legacy=Function('module',files.map(read).join('\n')+';return TinyVision')()
  return new Legacy(read('ref/vision-3k-v7.bin'))
 }
 const build={v8:'3k-v8',v11:'3k-v11',v11fast:'3k-v11',v11wide:'3k-v11',v11plus:'3k-v11',v12:'5k-v12',v13:'5k-v13',v14:'5k-v14',v15:'5k-v15',v16:'5k-v16',v17:'5k-v17',v18:'5k-v18',v19:'5k-v19',v20:'5k-v20',v21:'5k-v21',v22:'5k-v22',v23:'5k-v23',v24:'5k-v24',v25:'5k-v25'}[source]
 if(!build)throw Error('Unknown model '+tag)
 const Model=require('../release/tiny-vision-'+(engine(tag)||build)+'.js')
 const file=source==='v11wide'?'ref/vision-3k-v11.0.bin':'release/vision-'+build+'.bin'
 const model=new Model(read(file))
 if(ablation.has(tag))model.config.set(ablation.get(tag),5)
 return model
}
module.exports.preset=preset
