// Count convolution work separately from timing. Use one fresh model per
// input and intercept only calls that reach the WASM scan in kernels/lib.rs.
'use strict'
const assert=require('node:assert/strict')

// network.rs::convolve and products. Count scalar input-by-weight
// multiplications in the Winograd domain, not equivalent direct MACs,
// instructions or total FLOPs. No transforms, activation, bias, output heads,
// resampling or postprocessing. Even layer 0 uses 16 padded inputs.
function scanProducts(w,h,second,third){
 let products=0
 for(let layer=0;layer<5;layer++){
  // lib.rs::scan shares the first 2 layers with the second network and
  // the first 3 with the third. Each remaining suffix runs once per branch.
  const copies=1+Number(layer>=2&&second)+Number(layer>=3&&third)
  const d=layer<3?1:2
  if(layer<4)w-=2
  h-=2*d
  // Each vertical phase produces four rows per tile, including a padded
  // last tile. The first four layers have 6×6 products per 4×4 output tile.
  // The vertical 3×1 layer transforms only rows, so it has 6 per column.
  let rows=0
  for(let phase=0;phase<d;phase++)rows+=Math.ceil((h-phase)/(4*d))
  const width=layer<4?6*Math.ceil(w/4):w
  products+=copies*rows*6*width*16*16
 }
 return products
}

function measure(Model,bytes,args,options={},parallel=false){
 const model=new Model(bytes),k=model.kernels
 assert(k,'Expected a WebAssembly SIMD engine')
 // Don't silently report a partial count on a fallback to GridNet.
 for(const net of [model.person.net,...model.grids]){
  net.pair=()=>{throw Error('Cannot count scalar fallback as Winograd work')}
 }
 let scans=0,cells=0,products=0
 const code=k.code
 k.code={...code,scan(...a){
  const result=code.scan(...a)
  const [,,,,u,v,,,,first,second,third]=a
  assert(first&&u>=9&&v>=15)
  scans++
  cells+=u*v
  products+=scanProducts(u,v,!!second,!!third)
  return result
 }}
 function finish(boxes){
  assert(Number.isSafeInteger(products))
  return {boxes,scans,cells,products}
 }
 // Replay the parallel schedule on this instrumented engine so that work
 // from both helpers and the coordinator is counted, with no timing here.
 if(parallel)return model.runPhoto(...args,i=>model.photoView(...args,i)).then(finish)
 return finish(model.run(...args,options))
}
module.exports={measure}
