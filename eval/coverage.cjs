// Isolate the geometry and score fusion so the fixtures need no COCO images.
const fs=require('node:fs'),assert=require('node:assert/strict')
const code=fs.readFileSync('release/tiny-vision-3k-v11.js','utf8')
const {coverage,wideView,farView,clipPerson}=Function('module',code+';return {coverage,wideView,farView,clipPerson}')()
const net=require('./model.cjs')('v11'),settings=net.coverage
const box=(x,y,w,h,score)=>({x,y,w,h,score,label:'person'})
assert.equal(settings.length,65)
const w=200,h=200,p=new Uint8Array(w*h*4)
for(let i=0;i<h;i++)p.fill(i,w*i*4,w*(i+1)*4)
const saved=p.slice()
const mock={
 raw(a,W,H,start){
  assert.equal(W,130)
  assert.equal(H,280)
  assert.equal(start*1.125,120)
  for(let y=0;y<H;y++)assert.equal(a[4*W*y],Math.min(y,199))
  return []
 },
 combine(){return [box(13,40,65,220,2),box(20,250,50,25,1)]}
}
const wide=wideView(mock,p,w,h,64,false,settings)
assert.deepEqual(wide,[box(20,40,100,160,2)])
assert.deepEqual(clipPerson(box(-20,-10,60,80,1),w,h),box(0,0,40,70,1))
assert.deepEqual(farView(net.person,p,w,h,[],null,settings.subarray(12)),[])
assert.deepEqual(p,saved)
const body=box(140,20,48,150,2),weak=box(35,40,70,160,.45)
const recovered=coverage(mock,p,w,h,[weak],65,false,null,settings)
assert.equal(recovered.length,1)
assert.equal(recovered[0].w,91) // Supported weak box expanded by 15% on each side.
assert.ok(recovered[0].score>.7)
assert.deepEqual(coverage(mock,p,w,h,[{...weak,score:1}],65,false,null,settings),[{...weak,score:1}])
// A real full scan with a fixed candidate to trigger the small-cell branch.
const real=net.person,base=real.combine
let runs=0
real.combine=function(views,height,limit){
 if(height===h)return [body]
 runs++
 return base.call(this,views,height,limit)
}
const run=opts=>net.run(p,w,h,{masks:false,...opts})
assert.deepEqual(run({fast:true}),[body])
assert.deepEqual(run({extended:false}),[body])
assert.equal(runs,0)
const all=run({threshold:-10})
assert.equal(runs,2)
assert.deepEqual(run({}),all.filter(b=>b.score>=.7))
assert.deepEqual(run({threshold:1.2}),all.filter(b=>b.score>=1.2))
assert.deepEqual(p,saved)
console.log('OK v11 extended passes, crop, clipping, support, deduplication and thresholds')

// The 11.0 binary still loads with no new image passes.
const prior=require('./model.cjs')('v11wide')
assert.deepEqual(prior.coverage,settings.subarray(0,23))
const {companions,borderPeople,zoomPeople}=Function('module',code+';return {companions,borderPeople,zoomPeople}')()
const older=fs.readFileSync('ref/vision-3k-v11.0.bin')
const full=fs.readFileSync('release/vision-3k-v11.bin')
assert.deepEqual(Buffer.concat([full.subarray(0,2283),full.subarray(-500)]),older)
const cfg=settings.subarray(23)
const left=box(40,30,44,150,2.7),right=box(91,45,43,140,-.25)
const pair=(views,anchor=left)=>companions([right],[],views,[anchor],w,h,cfg.subarray(29))
assert.equal(pair([[right],[right]]).length,1)
assert.equal(pair([[right],[right]])[0].score,.75)
assert.deepEqual(pair([[right],[]]),[])
assert.deepEqual(pair([[right],[right]],{...left,x:0}),[])
assert.deepEqual(pair([[right],[right]],{...left,x:89}),[])
assert.deepEqual(zoomPeople(null,null,w,h,[],[left],cfg),[])
assert.deepEqual(zoomPeople(null,null,2000,1000,[],[left,right],cfg),[])
// A reflected anchor may be partly out of frame. Keep only the real area,
// and reject a reflection whose visible portion is too small.
const borderMock={
 raw(a,W,H){
  assert.equal(W,144);assert.equal(H,156)
  assert.equal(a[0],a[4*W*29])
  return []
 },
 combine(){return [box(7,26,33,66,5),box(-28,26,36,66,5)]}
}
const visible=borderPeople(borderMock,p,w,h,[],[],[body],cfg.subarray(14))
assert.equal(visible.length,1)
assert.equal(visible[0].x,0)
assert.ok(visible[0].w>40&&visible[0].w<43)
assert.deepEqual(p,saved)
