'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const root=require('node:path').resolve(process.argv[2]||__dirname+'/..')
const src=fs.readFileSync(process.argv[3]||root+'/demo/playback.js','utf8')
const Overlay=Function('FrameMotion',src+';return PlaybackOverlay')(require(root+'/demo/motion.js'))
const a={id:1,x:0,y:20,w:32,h:84,score:1.2,trail:[[12,61],[16,62]]}
const b={...a,id:2,x:120,trail:[[136,62]]}
const copy=structuredClone([a,b])

// Each stage has a 30 ms time constant. A stationary target must give
// the same response at a given media time whatever the refresh rate.
for(const hz of [25,30,60,120]){
 const view=new Overlay()
 view.observe([a,b],0,.4,.4)
 assert.deepEqual(view.frame(0),[a,b])
 const next={...a,x:12,y:16,w:40,h:90}
 view.observe([b,next],0,.4,.4)
 let last=0
 for(let j=1;j<=hz;j++){
  const [other,box]=view.frame(j/hz)
  assert.deepEqual(other,b)
  const q=j/hz/.030,weight=1-(1+q)*Math.exp(-q)
  for(const key of ['x','y','w','h'])
   assert.ok(Math.abs(box[key]-a[key]-weight*(next[key]-a[key]))<1e-10)
  assert.ok(box.x>=last&&box.x<=next.x);last=box.x
 }
 // A discontinuity snaps both stages, so no previous residual leaks out.
 const far={...a,x:500}
 view.observe([far],1,.4,.4)
 for(const t of [1,1.1,1.5])assert.deepEqual(view.frame(t),[far])
}

const view=new Overlay()
for(let j=0;j<600;j++){
 const t=j/60
 if(j%6===0)view.observe([a,b],t,.4,.4)
 assert.deepEqual(view.frame(t),[a,b])
}
view.observe([],10,.4,.4)
const [ghost]=view.frame(10)
assert.equal(ghost.id,1)
assert.ok(ghost.estimateAlpha>0&&ghost.estimateAlpha<1)
assert.deepEqual(view.frame(10.21),[])
view.observe([b],10.25,.4,.4)
assert.deepEqual(view.frame(10.25),[b])
view.observe([],10.3,.4,.4)
assert.deepEqual(view.frame(10.3),[])
view.reset()
view.observe([a,b],11,.4,.4)
view.frame(11)
view.observe([b],11.1,.4,.4)
view.threshold(.7)
assert.deepEqual(view.frame(11.1),[b])
assert.deepEqual([a,b],copy)
console.log('OK overlay response, snap, track isolation, stationary boxes, expiry and threshold')
