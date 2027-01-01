// CPU-only workload audit. Run after freezing rank.json and propose.
// node hl/hybrid/count.cjs TRAINSET > EXP5/compute.json
// The observed grid sizes and network selections are exact. MAC counts are
// dense-equivalent convolution estimates from GridNet.forward, not timings,
// hardware instruction counts, or a total for either complete detector.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp')
const TinyVision=require('../../release/tiny-vision-5k-v26.2.js')
const {createHybrid}=require('./hybrid.cjs')
const read=file=>fs.readFileSync(path.join(__dirname,file))
const hash=data=>createHash('sha256').update(data).digest('hex')
const names=['base','A','B']
function totals(){
 return {scans:0,inputCells:0,outputCells:0,activeHeads:0,headOutputCells:0,
         convMACs:0,layerMACs:[0,0,0,0,0],byHeads:{},byNetwork:{}}
}
function count(t,kernel,{size:[u,v]},nets){
 const networks=[...kernel.networks.keys()] // Kernels.open([person.net,...grids])
 const active=nets.filter(Boolean)
 assert(nets[0]&&nets.length===3&&active.every(net=>networks.includes(net)))
 const w=u-8,h=v-14,cells=w*h
 assert(w>0&&h>0)
 const heads=active.map(net=>names[networks.indexOf(net)])
 t.scans++;t.inputCells+=u*v;t.outputCells+=cells
 t.activeHeads+=heads.length;t.headOutputCells+=cells*heads.length
 const group=t.byHeads[heads.join('+')]??={scans:0,inputCells:0,outputCells:0,convMACs:0}
 group.scans++;group.inputCells+=u*v;group.outputCells+=cells
 for(const name of heads){
  const net=t.byNetwork[name]??={scans:0,outputCells:0}
  net.scans++;net.outputCells+=cells
 }
 // Each branch shares its prefix with slot 0, regardless of its name.
 for(let layer=0;layer<5;layer++){
  const {kw,d,c,weights}=nets[0].conv[layer]
  u-=kw-1;v-=2*d
  assert.equal(weights.length,3*kw*c*16)
  const copies=1+Number(!!nets[1]&&layer>=2)+Number(!!nets[2]&&layer>=3)
  const macs=u*v*weights.length*copies
  t.layerMACs[layer]+=macs;t.convMACs+=macs;group.convMACs+=macs
 }
 assert.equal(u,w);assert.equal(v,h)
 assert(Number.isSafeInteger(t.convMACs))
}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 const root=process.argv[2]
 const labels=fs.readFileSync(path.join(root,'labels.json'))
 assert.equal(hash(labels),'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076')
 const dev=JSON.parse(labels).filter((_,i)=>i%10===0).slice(0,20)
 assert.equal(dev.length,20)
 const weights=read('../../release/vision-5k-v26.bin')
 const net=new TinyVision(weights)
 assert(net.kernels,'WASM SIMD is required')
 const hybrid=await createHybrid()
 const kernel=Object.getPrototypeOf(net.kernels),scan=kernel.scan
 const grid=Object.getPrototypeOf(net.person.net),forward=grid.forward
 const v262=totals(),candidate=totals()
 let current
 try{
  grid.forward=function(){throw Error('Unexpected non-kernel scan')}
  kernel.scan=function(r,level,nets,observe){
   const peaks=scan.call(this,r,level,nets,observe)
   count(current,this,level,nets)
   return peaks
  }
  for(const {id,width,height} of dev){
   const file=path.join(root,'data',String(id).padStart(12,'0')+'.jpg')
   const {data,info}=await sharp(file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   assert.equal(width,info.width);assert.equal(height,info.height)
   const before=hash(data)
   current=v262
   net.run(data,width,height)
   assert.equal(hash(data),before)
   current=candidate
   const {scans,inputCells,outputCells}=candidate
   await hybrid.run(data,width,height)
   assert.equal(hash(data),before)
   const stats=hybrid.lastStats
   assert.equal(candidate.scans-scans,stats.scans)
   assert.equal(candidate.outputCells-outputCells,stats.cells)
   assert.equal(candidate.inputCells-inputCells,stats.inputCells)
  }
 }finally{
  kernel.scan=scan;grid.forward=forward
  await hybrid.close()
 }
 const files=['../../release/tiny-vision-5k-v26.2.js','../../release/vision-5k-v26.bin',
              'hybrid.cjs','rank.json','propose','../pipe.cjs','count.cjs']
 const result={images:dev.length,ids:dev.map(g=>g.id),labelsSHA256:hash(labels),
  sha256:Object.fromEntries(files.map(f=>[f,hash(read(f))])),
  mode:require('./rank.json').defaultMode,
  scope:'Synchronous v26.2 photo and frozen hybrid, first 20 development images. Grid cells counted once per scan, headOutputCells once per active head. Dense-equivalent shared convolution MACs only. Excludes HL, preprocessing, projections, activations, verification and postprocessing.',
  v262,hybrid:candidate,ratiosV262OverHybrid:{}}
 for(const name of ['scans','inputCells','outputCells','activeHeads','headOutputCells','convMACs'])
  result.ratiosV262OverHybrid[name]=candidate[name]?v262[name]/candidate[name]:null
 console.log(JSON.stringify(result,null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
