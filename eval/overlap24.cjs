// Boundary conditions of the photo-only neighbour check.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const code=fs.readFileSync('release/tiny-vision-5k-v24.js','utf8')
const {TinyVision,overlap24,features24,mergeScale}=Function('module',code+';return {TinyVision,overlap24,features24,mergeScale}')()
const model=fs.readFileSync('release/vision-5k-v24.bin')
const previous=fs.readFileSync('release/vision-5k-v23.bin')
assert.equal(model.length,4917)
assert.deepEqual(model.subarray(0,previous.length),previous)
const net=new TinyVision(model)
assert.deepEqual(net.pair,fs.readFileSync('person/overlap24.bin'))
assert.deepEqual([...net.pair.subarray(82)],[20,55,90])
for(const [offset,value] of [[82,0],[82,100],[83,0],[83,100],[84,0],[84,101]]){
 const bad=Buffer.from(model)
 bad[4832+offset]=value
 assert.throws(()=>new TinyVision(bad),/Invalid overlap/)
}
for(const [offset,value] of [[74,0],[74,NaN],[78,Infinity]]){
 const bad=Buffer.from(model)
 bad.writeFloatLE(value,4832+offset)
 assert.throws(()=>new TinyVision(bad),/Invalid overlap/)
}
const opts=Buffer.alloc(85)
opts.writeFloatLE(1,74)
opts.set([50,55,90],82)
const box=(x,score=.9)=>({x,y:20,w:60,h:110,score,label:'person'})
const b=box(10),p=box(34,-1),min=net.config[2]/100
const peaks=[[{b:p}],[],[{b:box(35,-1)}],[]]
const run=(kept=[b],base=[b],sets=peaks)=>overlap24(160,160,base,sets,[],kept,min,opts)
assert.equal(features24(p,b,3/7,1,160,160,0,[peaks[0],peaks[2],[],[],[]]).length,74)
assert.deepEqual(run(),[box(34,.7)])
assert.deepEqual(run([]),[])
assert.deepEqual(run([b],[]),[])
assert.deepEqual(run([b],[box(10,.69)]),[])
assert.deepEqual(run([box(14)]),[]) // anchor no longer corresponds to a retained detection
assert.deepEqual(run([b,box(47)]),[]) // another accepted box already covers this person
for(const x of [15,44]){
 assert.deepEqual(run([b],[b],[[{b:box(x)}],[],[],[]]),[])
}
opts.writeFloatLE(-.25,78)
assert.deepEqual(run(),[])
opts.writeFloatLE(.25,78)
assert.deepEqual(mergeScale([b,box(34,.35)],run(),min),[box(34,.95),b])
assert.deepEqual(mergeScale([b,box(34,.35)],run(),min).filter(p=>p.score>=.9),[box(34,.95),b])
console.log('Verified v24 neighbour support, suppression, score and byte boundaries.')
