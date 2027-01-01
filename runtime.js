// v26 keeps the v25 stream as a standalone prefix for fast detection.
// Coordinates use the top-left pixel origin.
class TinyVision{
 // simd:false selects plain JavaScript, the reference for the SIMD engine.
 constructor(input,{simd=true}={}){
  if(!(input instanceof Uint8Array)||![4805,5000].includes(input.length))throw Error('Invalid TinyVision weights')
  this.mix=input.length===5000?photoMix.decode(input):null
  const bytes=expand25(input.subarray(0,4805))
  // A second person must have independent support and a retained neighbour.
  const pair=this.pair=bytes.subarray(5249,5334)
  const pairView=new DataView(pair.buffer,pair.byteOffset,pair.byteLength)
  if(!Number.isFinite(pairView.getFloat32(74,true))||pairView.getFloat32(74,true)<=0||
     !Number.isFinite(pairView.getFloat32(78,true))||!pair[82]||pair[82]>=100||
     !pair[83]||pair[83]>=100||!pair[84]||pair[84]>100)
   throw Error('Invalid overlap settings')
  // Video A-grid level stride, minimum group size, and agreement margin.
  const video=this.video=bytes.subarray(5246,5249)
  if(!video[0]||!video[1]||video[2]>100)throw Error('Invalid video settings')
  // Minimum number of base detections and shared cutoff for the
  // small-person and weak-evidence checks at the standard setting.
  const scene=this.scene=bytes.subarray(5244,5246)
  if(!scene[0]||!scene[1]||scene[1]>=100)throw Error('Invalid scene settings')
  const c=this.coverage=bytes.subarray(2260,3045)
  if(!c[0]||c[0]>=100||c[1]>100||!c[12]||c[12]>100||!c[14]||!c[15]||!c[16]||!c[17])throw Error('Invalid coverage settings')
  if(!c[23]||c[23]>100||c.subarray(24,28).includes(0)||!c[37]||c[37]>100||!c[41])throw Error('Invalid context settings')
  const learned=c.subarray(65)
  const view=new DataView(learned.buffer,learned.byteOffset,learned.byteLength)
  for(const [off,end] of [[48,68],[679,695]]){
   for(let i=off;i<end;i+=4){
    const v=view.getFloat32(i,true)
    if(!Number.isFinite(v)||((i===48||i>=679&&i<691)&&v<=0))throw Error('Invalid classifier scale')
   }
  }
  const config=learned.subarray(695)
  if(config[0]<50||config[1]<50||!config[3]||config[3]>100||config[24]>120||
     config.subarray(4,10).some((lo,i)=>lo+256*config[i+10]<80))
   throw Error('Invalid detail settings')
  this.person=new BodyDetector(bytes.subarray(0,2260))
  this.grids=alternateGrids(bytes,bytes.subarray(3045,4201))
  this.rank=[bytes.subarray(4201,4366),bytes.subarray(4366,4531)]
  this.headWeights=bytes.subarray(4531,4903)
  this.config=bytes.subarray(4903,4933)
  const v=this.config
  if(v[0]<25||v[1]<110||!v[2]||v[2]>100||!v[3]||v[3]>120||
     v[8]<25||v[9]<25||v[10]>=v[11]||v[11]>100||!v[12]||!v[13]||!v[14]||v[14]>64||v[15]<135||v[17]<135)
   throw Error('Invalid scale settings')
  if(!v[20]||!v[23]||v[19]>100)throw Error('Invalid distance settings')
  if(v[25]>64||!v[26]||!v[27]||v[27]>8)throw Error('Invalid group settings')
  this.fine=new DataView(bytes.buffer,bytes.byteOffset+4933,54)
  const scale=this.fine.getFloat32(46,true)
  if(!Number.isFinite(scale)||scale<=0||!Number.isFinite(this.fine.getFloat32(50,true)))
   throw Error('Invalid fine classifier scale')
  const peaks=this.peaks=bytes.subarray(4987,4991)
  if(!peaks[0]||peaks[1]<v[14]||peaks[1]>64||!peaks[2]||peaks[2]>100||peaks[3]>100)
   throw Error('Invalid peak settings')
  const classifier=bytes.subarray(4991,5134)
  this.verifier=new DataView(classifier.buffer,classifier.byteOffset,143)
  // Rank coefficients now decode directly to int8. Their trailing affine
  // parameters still require positive scales and a finite bias.
  for(const block of [...this.rank,this.headWeights,classifier]){
   const n=block===classifier?8:12
   const view=new DataView(block.buffer,block.byteOffset+block.length-n,n)
   for(let i=0;i<n;i+=4){
    const v=view.getFloat32(i,true)
    if(!Number.isFinite(v)||(i<n-4&&v<=0))throw Error('Invalid classifier scale')
   }
  }
  const guard=this.guard=bytes.subarray(5134,5141)
  const margin=bytes[5141]
  if(!margin||margin>40)throw Error('Invalid empty-scene margin')
  this.emptyMargin=margin/100
  const peer=this.peerWeights=bytes.subarray(5142,5244)
  const pd=new DataView(peer.buffer,peer.byteOffset,102)
  const step=pd.getFloat32(84,true)
  if(!(step>0)||!Number.isFinite(step)||!Number.isFinite(pd.getFloat32(88,true))||
     peer[92]<24||peer[93]>100||!peer[94]||!peer[95]||peer[95]>=100||
     !peer[96]||peer[96]>=100||peer[97]>100||!peer[98]||!peer[99]||!peer[100]||!peer[101])
   throw Error('Invalid peer settings')
  if(!guard[0]||guard[0]>100||!guard[1]||guard[1]>=100||guard[2]>100||guard[3]<70||guard[4]<24||!guard[5]||!guard[6]||guard[6]>=100)
   throw Error('Invalid verification settings')
  this.tracker=new Tracker()
  this.kernels=simd?Kernels.open([this.person.net,...this.grids]):null
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,threshold=.7,minHeight=64,time=null,fast=false,crowds=true,extended=!fast,verify=true,mix=true}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  // The mixed classifier was calibrated at exactly these photo settings.
  // Only track its final output, never an individual transformed view.
  if(people&&mix&&this.mix&&!fast&&extended&&verify===true&&threshold===.7&&minHeight===64){
   const boxes=photoMix.run(this,p,w,h)
   return time===null?boxes:this.tracker.update(boxes,time)
  }
  const a=people?this.accelerate(p,w,h,()=>{
   if(fast&&!extended&&minHeight===64)return smallVideo(this,p,w,h,threshold,crowds)
   if(!fast)return runViews(this.person,this.photoViews(p,w,h,threshold,minHeight,extended,verify))
   return this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null)
  }):[]
  return time===null?a:this.tracker.update(a,time)
 }
 // Standard stills only. A scheduler may dispatch a view to a separate
 // instance with identical weights. The synchronous run() API is unchanged.
 async runPhoto(p,w,h,dispatch,schedule){
  if(!this.mix||!this.kernels||!dispatch)return this.run(p,w,h)
  if(p.length!==w*h*4||w<1||h<1)throw Error('Invalid input')
  return photoMix.run(this,p,w,h,dispatch,schedule)
 }
 photoView(p,w,h,source,assist){
  if(!this.mix||!this.kernels||![2,3,4].includes(source)||p.length!==w*h*4||w<1||h<1)
   throw Error('Invalid photo worker request')
  return photoMix.transformed(this,p,w,h,source,assist)
 }
 photoSupport(p,w,h,secondHeight,part){
  if(!this.mix||!this.kernels||p.length!==w*h*4||w<1||h<1||
     (secondHeight!==0&&secondHeight!==this.mix.table[3]))throw Error('Invalid support request')
  return photoMix.support(this,p,w,h,secondHeight,part)
 }
 // A job is either the coordinator, a transformed image (2..4), or
 // independent coverage scans for one of those images. send() must use
 // a separate model per concurrent job, with identical weights.
 photoJob(frame,send,threads=4,view=0,secondHeight=0){
  const {data,width,height}=frame
  if(view===-1||view===-2||view===-3)return this.photoSupport(data,width,height,secondHeight,view)
  if(!view&&(!send||threads<4||!this.mix||!this.kernels))return this.run(data,width,height)
  // Four lanes run the original plus three transforms. With more
  // capacity, split the largest transform first, then the original.
  const split=threads>=({4:5,0:6,3:7})[view]
  const assist=split?async(data,width,height,secondHeight)=>{
   const frame={data,width,height}
   if(!assist.wide)return send({view:-1,frame,secondHeight})
   // The largest view has two helpers: wide + detail, border + zoom.
   // Drain both before reuse. Missing fields are computed locally.
   const part=async view=>{try{return await send({view,frame})}catch{return null}}
   const [wide,edge]=await Promise.all([part(-2),part(-3)])
   return {...wide,...edge}
  }:null
  if(assist)assist.wide=threads>=8&&view===4&&this.mix.table[18]===64
  if(view)return this.photoView(data,width,height,view,assist)
  return this.runPhoto(data,width,height,i=>send({view:i,frame}),{third:true,assist})
 }
 // Attach the pixels to the SIMD engine during compute(). A huge photo can
 // exceed the memory that the browser grants, then plain JavaScript runs.
 accelerate(p,w,h,compute){
  const {kernels}=this
  if(kernels)try{
   kernels.begin(p,w,h)
   return compute()
  }catch(e){
   if(!(e instanceof KernelMemoryError))throw e
  }finally{kernels.end()}
  return compute()
 }
 // A photo (including a paused frame) has more views than a playing frame.
 // Only grid inference crosses the CPU/GPU boundary. All decisions about
 // which views to open, the thresholds and merging use this same code.
 *photoViews(p,w,h,threshold,minHeight,extended,verify,gpu=false,pyramid=null,memo=null){
  if(!extended||minHeight>64||minHeight>h||w*h>this.config[3]*10000)
   return yield* this.person.views(p,w,h,threshold,minHeight,false,extended?this.coverage:null,null,null,memo)
  const empty=[],detail=[]
  const boxes=yield* this.person.views(p,w,h,-Infinity,minHeight,false,this.coverage,(b,z)=>{
   if(z>=-this.emptyMargin)empty.push({...b,score:.7+(z+this.emptyMargin)})
  },verify?(b,z)=>detail.push({...b,score:z}):null,memo)
  const streams=gpu?yield {alternate:true,useFine:needsFine(this,boxes)}:pyramid?.(needsFine(this,boxes))
  return scaleAdditions(this,p,w,h,boxes,verify,empty,detail,streams).filter(b=>b.score>=threshold)
 }
}
TinyVision.VideoGPU=VideoGPU
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
