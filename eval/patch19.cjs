// Compare both patch outputs independently of changes to the rest of the detector.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
function patches(version){
 const file=path.join(__dirname,'..','release','tiny-vision-5k-v'+version+'.js')
 const src=fs.readFileSync(file,'utf8')
 return Function('module',src+'\nreturn {patchDescriptor,patchVector}')({})
}
const old=patches(18),current=patches(19),w=83,h=101
let seed=19
const floats=Float64Array.from({length:w*h*4},()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32)*255)
const bytes=Uint8Array.from(floats)
const clamped=new Uint8ClampedArray(bytes.length+7).subarray(7)
// Equal red and green gradients with different directions test the tie rule.
for(let i=0;i<w*h;i++){
 clamped[i*4]=i%w
 clamped[i*4+1]=Math.floor(i/w)
 clamped[i*4+3]=255
}
const boxes=[{x:26.5,y:17.5,w:24,h:60},{x:-9,y:-20,w:48,h:139},{x:73.5,y:81,w:18,h:32}]
for(const pixels of [bytes,clamped,Buffer.from(bytes),floats,Array.from(floats)]){
 for(const box of boxes)for(const name of ['patchDescriptor','patchVector']){
  const args=[pixels,w,h,box]
  const bits=v=>Buffer.from(v.buffer,v.byteOffset,v.byteLength)
  assert.deepEqual(bits(current[name](...args)),bits(old[name](...args)),
   name+' '+pixels.constructor.name+' '+JSON.stringify(box))
 }
}
console.log('OK v18 patch parity for byte and fractional RGBA, channel ties and clipped boxes')
