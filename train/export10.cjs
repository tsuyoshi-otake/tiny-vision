// Built from the v9 pipeline. All extra learned values live in the binary.
const fs=require('node:fs'),assert=require('node:assert/strict')
const read=fs.readFileSync,src=f=>read(f,'utf8')
const v9=read('release/vision-3k-v9.bin')
assert.equal(v9.length,3037)
const settings=Buffer.from(v9.subarray(2247,2265))
const head=v9.subarray(1887,2247)
// Minimum peer count, peer score x100, max overlap %, vertical tolerance %,
// log height ratio x100 and score boost x100. All six settings are counted.
const crowd=Buffer.from([2,150,20,50,60,40])
const model=Buffer.concat([v9.subarray(0,1887),head,settings,read('person/ratio.bin'),crowd,v9.subarray(-772)])
assert.equal(model.length,3064)
assert.deepEqual(model.subarray(-772),v9.subarray(-772))
const detector=src('person/detector.js')
const views=src('person/multiview.js')
const mask=src('mask/mask.js')
 .replace('predict(rgba,w,h,box){','predict(rgba,w,h,box,raw=false){')
 .replace('    for(let i=0;i<n;i++)result[i]=','    if(raw)return {p,r}\n    for(let i=0;i<n;i++)result[i]=')
assert(mask.includes('if(raw)return {p,r}'))

const code=[detector,views,src('person/evidence.js'),mask,src('car/car.js'),
 src('portrait/portrait.js'),src('track/track.js'),
 src('runtime.js').replace('new BodyDetector(', 'new EvidenceDetector(')].join('\n')
fs.writeFileSync('release/vision-3k-v10.bin',model)
fs.writeFileSync('release/tiny-vision-3k-v10.js',code)
console.log('v10',model.length,'bytes')
