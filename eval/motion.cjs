const assert=require('node:assert/strict'),Motion=require('../demo/motion.js')
const W=256,H=144
const boxes=Array.from({length:15},(_,i)=>({x:11+i%5*46,y:12+Math.floor(i/5)*40,w:16,h:28}))
function frame(dx,dy,empty=false){
 const p=new Uint8Array(W*H*4)
 if(empty)return p
 for(const b of boxes)for(let y=0;y<b.h;y++)for(let x=0;x<b.w;x++){
  const i=((y+b.y+dy)*W+x+b.x+dx)*4
  p[i]=p[i+1]=p[i+2]=45+((x*67+y*103+x*y*13)%210);p[i+3]=255
 }
 return p
}
const motion=new Motion(),push=(p,t)=>motion.push(p,W,H,t)
const a=boxes[0]
for(let i=0;i<5;i++)push(frame(i*2,-i),i/25)
for(const b of boxes){
 assert.deepEqual(motion.offset(b,0),[8,-4])
 assert.deepEqual(motion.offset({...b},0),[8,-4])
 assert.deepEqual(motion.offset(b,.08),[4,-2])
}
push(frame(6,0),.2)
assert.deepEqual(motion.offset(a,0),[6,0])
for(const t of [-.2,.2,.5,NaN])assert.deepEqual(motion.offset(a,t),[0,0])
assert.deepEqual(motion.offset({...a,x:-32},0),[0,0])
assert.equal(push(frame(0,0,true).fill(230),.24),true)
assert.deepEqual(motion.offset(a,0),[0,0])
assert.equal(push(frame(0,0,true).fill(228),.28),false)
assert.deepEqual(motion.offset(a,.24),[0,0])
assert.equal(push(frame(0,0,true).fill(229),.62),false)
assert.equal(motion.frames.length,1)
assert.equal(push(frame(0,0),2),true);push(frame(1,1),2.04)
assert.deepEqual(motion.offset(a,2),[1,1])
assert.equal(push(frame(0,0),1.99),true)
assert.equal(motion.push(new Uint8Array(4*W*H),H,W,2.03),true)
assert.deepEqual(motion.offset(a,2),[0,0])
motion.reset()
const left=frame(0,0),right=frame(1,0)
push(left,0)
push(Uint8Array.from(left,(u,i)=>Math.round(u*.66+right[i]*.34)),.04)
const [dx,dy]=motion.offset(a,0)
assert.ok(dx>.15&&dx<.55&&Math.abs(dy)<.2)
motion.reset()
const samples=Array.from({length:12},(_,i)=>frame(Math.min(i,12-i),0))
const times=[]
for(let j=0;j<150;j++){
 // Refresh detections every ten ticks, with an eight-tick inference delay.
 const t=performance.now(),start=Math.max(0,j-j%10-8)
 push(samples[j%12],j/25)
 for(const b of boxes)motion.offset(b,start/25)
 if(j>=30)times.push(performance.now()-t)
}
assert.deepEqual(motion.offset(a,0),[0,0])
assert.ok(motion.frames.length<=26)
times.sort((a,b)=>a-b)
console.log('OK motion, 15 boxes at 256x144, 120 ticks, median',times[60].toFixed(3),'ms, p95',times[114].toFixed(3),'ms')

// The UI bridges changes in detector resolution without changing the input
// box, mask or the tracker history. A seek must drop the last overlay too.
const Playback=Function('FrameMotion',require('node:fs').readFileSync('demo/playback.js','utf8')+';return PlaybackOverlay')(Motion)
const view=new Playback()
const person={id:1,x:a.x*2,y:a.y*2,w:a.w*2,h:a.h*2,mask:new Uint8Array(2048),trail:[[7,8]]}
const copy=structuredClone(person)
view.motion.push(left,W,H,0)
view.motion.push(right,W,H,.04)
view.observe([person],0,.5,.5)
const projected=view.frame(.04)[0]
assert.equal(projected.x,person.x+2)
assert.equal(projected.mask,person.mask)
view.observe([{...person,x:person.x+10}],.04,.5,.5)
const next=view.frame(.06)[0]
assert.ok(next.x>projected.x&&next.x<person.x+10)
assert.deepEqual(person,copy)
view.reset()
assert.deepEqual(view.frame(0),[])

// A single sighting cannot leave a ghost. For established tracks the grace
// interval starts at the reply, even if inference took longer than 200 ms.
const known={...person,score:1.3,trail:[[5,8],[7,8]]}
view.observe([person],0,.5,.5)
view.observe([],.04,.5,.5)
assert.deepEqual(view.frame(.04),[])
view.observe([known],.08,.5,.5)
view.motion.push(left,W,H,.08)
view.frame(.08)
view.observe([],.12,.5,.5,.36)
const ghost=view.frame(.36)[0]
assert.equal(ghost.id,known.id)
assert.equal(ghost.mask,undefined)
assert.ok(ghost.estimateAlpha>0&&ghost.estimateAlpha<1)
view.motion.push(right,W,H,.16)
const faded=view.frame(.46)[0]
assert.ok(faded.x>ghost.x)
assert.ok(faded.estimateAlpha>0&&faded.estimateAlpha<ghost.estimateAlpha)
assert.deepEqual(view.frame(.56),[])
assert.equal(view.tracks.size,0)
assert.equal(known.mask,person.mask)
assert.deepEqual(known.trail,[[5,8],[7,8]])

// A second miss ends the bridge immediately. Reacquiring the ID restores
// the real mask and removes the dashed box without creating another ID.
view.reset()
view.observe([known],0,.5,.5)
view.observe([],.04,.5,.5)
assert.equal(view.frame(.04).length,1)
view.observe([],.08,.5,.5)
assert.deepEqual(view.frame(.08),[])
view.observe([known],.12,.5,.5)
view.observe([],.16,.5,.5)
view.observe([known],.2,.5,.5)
assert.deepEqual(view.frame(.2),[known])
view.observe([],.24,.5,.5)
view.threshold(.7)
assert.deepEqual(view.frame(.25),[])
view.observe([known],.28,.5,.5)
view.threshold(1.2)
assert.deepEqual(view.frame(.28),[known])
view.observe([],.32,.5,.5)
assert.deepEqual(view.frame(.32),[])
view.observe([known],.36,.5,.5)
view.observe([],.4,.5,.5)
view.reset()
assert.deepEqual(view.frame(.41),[])

// Exercise the actual renderer with a minimal canvas and DOM. Only real
// detections receive a badge and contribute to the displayed count.
const app=require('node:fs').readFileSync('demo/app.js','utf8')
const draw=app.slice(app.indexOf('function render('),app.indexOf('function videoTime('))
let dashed=0,badges=0
const pen={clearRect(){},strokeRect(){},save(){},restore(){},setLineDash(pattern){if(pattern.length)dashed++}}
const people={},render=Function('pen','$','canvas','fg','badge',draw+';return render')(
 pen,id=>id==='people'?people:{checked:id!=='trail'},{},'green',()=>badges++)
render([ghost])
assert.equal(people.textContent,'0')
render([{...person,mask:undefined},ghost])
assert.equal(people.textContent,'1')
assert.equal(dashed,2)
assert.equal(badges,1)
console.log('OK playback, one missed reply, motion, expiry, reset and counts')
