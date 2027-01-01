// Rebuild the experimental browser / Node bundle from the pinned release.
// Replace only unique fragments. Never write to release/ or the demo.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const at=name=>path.resolve(__dirname,name)
const read=name=>fs.readFileSync(at(name),'utf8')
const sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const input='../../release/tiny-vision-5k-v26.2.js',output='tiny-vision-5k-v26.3.js'
const ref=JSON.parse(read('../../results/coco26.2.json')).settings
const bin=fs.readFileSync(at('../../release/vision-5k-v26.bin'))
assert.equal(sha(bin),ref.weights)
assert.equal(bin.length,5000)
let js=read(input)
assert.equal(sha(js),ref.js[1])
const before=Buffer.byteLength(js)
function change(a,b){
 assert.equal(js.split(a).length,2,a)
 js=js.replace(a,()=>b)
}
// Emit only the learned branch and the two permutations, not the search log.
const {feature,cut,left,right}=JSON.parse(read('results/search.json')).policy
assert.equal(feature,'luma')
assert(Number.isInteger(cut)&&cut>=0&&cut<=1020)
for(const a of [left,right])assert.deepEqual(a.slice().sort(),[1,2,3,4])
const rule=read('schedule.js').replace('LUMA_CUT',String(cut))
 .replace('LEFT_ORDER',JSON.stringify(left)).replace('RIGHT_ORDER',JSON.stringify(right))
const extras=[rule,read('needs-last.js'),read('needs-pair.js')].join('\n')
change('const DIM=115',extras+'\nconst DIM=115')
change('if(pyramids.has(fine))return pyramids.get(fine)',`if(pyramids.has(fine))return pyramids.get(fine)
    if(simd&&minHeight!==64&&pyramids.has(!fine)){
     const streams=completePyramid(model,p,w,h,pyramids.get(!fine),fine)
     pyramids.set(fine,streams)
     return streams
    }`)
change('  for(const i of [4,2,1])if(!jobs.has(i))evaluate(i)','  if(jobs.size)for(const i of [4,2,1])if(!jobs.has(i))evaluate(i)')
change('   if(needsThird(views,base,c))evaluate(3)',`   const [i,j,a,b]=photoOrder(p,w,h)
   evaluate(i)
   evaluate(j)
   if(needsPair(views,base,c,a,b)){
    evaluate(a)
    if(needsLast(views,base,c,b))evaluate(b)
   }`)
// At full concurrency all transforms can start together. Prioritize
// the learned second view. Always commit results in consensus order.
change('  for(const i of [4,3,2]){',`  const first=schedule?.third?photoOrder(p,w,h)[1]:4
  for(const i of first===2?[2,3,4]:[4,3,2]){`)
// Use the available helper even if a transformed image has only one
// strong normal candidate. Detail is then certain. The original zoom
// gate still decides whether the speculative zoom can be used.
change('if(!assist||!base.length||base.length<cfg[28]||!needsFine(model,base))return true',
 `if(!assist||!base.length)return true
  if(start&&(base.length<cfg[28]||!needsFine(model,base)))return true`)
change('  memo.pyramids.set(true,streams)',`  memo.pyramids.set(true,streams)
  if(!start)memo.pyramids.set(false,[streams[0],streams[1],[]])`)
const origPool=read('../../photo-pool.cjs')
assert.equal(sha(origPool),'82f599f4f9bbe1c5c710b5e92b95df58a0248f6fac2cbd08384b060aa7e4757f')
const pool=origPool.replace('./release/tiny-vision-5k-v26.2.js','./'+output)
fs.writeFileSync(at(output),js)
fs.writeFileSync(at('photo-pool.cjs'),pool)
console.log({weights:bin.length,js:Buffer.byteLength(js),delta:Buffer.byteLength(js)-before,pool:Buffer.byteLength(pool),sha256:sha(js)})
// Offline sample page without media, made from the release's blank HTML.
const html=read('../../release/tiny-vision-5k-v26.2.html')
assert.equal(sha(html),'69f46054248216c2a9bed22d8cda227e451ef088230f48c492b46b22f9a0ad66')
assert.equal(html.split(read(input)).length,2)
const page=html.replace(read(input),()=>js)
 .replaceAll('5K v26.2','5K v26.3 HL 試作版')
 .replaceAll('4通り','最大4通り')
fs.writeFileSync(at(output.replace('.js','.html')),page)
console.log({html:Buffer.byteLength(page),sha256:sha(page)})
