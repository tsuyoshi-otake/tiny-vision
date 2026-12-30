// Run from the repository root after the normal v8 build.
const fs=require('node:fs'),assert=require('node:assert/strict')
const read=fs.readFileSync
const v8=read('release/vision-3k-v8.bin')
assert.equal(v8.length,3026)
assert.deepEqual([...v8.subarray(2247,2254)],[2,40,100,0,190,120,88])
// All detector settings selected on the development splits are serialized.
// IoU %, coordinate weight %, RMS offset/threshold in hundredths, short
// height in px, short and isolation costs, support IoU, support reference,
// height cost, ramp width, NMS IoU, milliradians, four grid IDs, x cost.
const settings=Buffer.from([40,50,150,185,105,160,35,30,175,0,25,40,83,0,0,1,2,30])
const v9=Buffer.concat([v8.subarray(0,2247),settings,v8.subarray(2254)])
assert.equal(v9.length,3037)
const runtime=read('runtime.js','utf8')
assert.equal(runtime.split('new BodyDetector(').length,2)
const js=['person/detector.js','person/multiview.js','mask/mask.js','car/car.js',
 'portrait/portrait.js','track/track.js'].map(p=>read(p,'utf8'))
js.push(runtime.replace('new BodyDetector(','new MultiViewDetector('))
fs.writeFileSync('release/vision-3k-v9.bin',v9)
fs.writeFileSync('release/tiny-vision-3k-v9.js',js.join('\n'))
console.log('v9',v9.length,'bytes')
