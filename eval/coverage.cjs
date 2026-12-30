// Isolate the geometry and score fusion so the fixtures need no COCO images.
const fs=require('node:fs'),assert=require('node:assert/strict')
const code=fs.readFileSync('release/tiny-vision-3k-v11.js','utf8')
const {coverage,wideView,farView,clipPerson}=Function('module',code+';return {coverage,wideView,farView,clipPerson}')()
const net=require('./model.cjs')('v11'),settings=net.coverage
const box=(x,y,w,h,score)=>({x,y,w,h,score,label:'person'})
assert.equal(settings.length,23)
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
assert.equal(runs,1)
assert.deepEqual(run({}),all.filter(b=>b.score>=.7))
assert.deepEqual(run({threshold:1.2}),all.filter(b=>b.score>=1.2))
assert.deepEqual(p,saved)
console.log('OK v11 extended passes, crop, clipping, support, deduplication and thresholds')
