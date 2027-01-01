const phases=[[1,0,0],[1/Math.sqrt(1.18),.5,-.5],[1.18**-.25,-.5,.25],[1.18**.25,.25,.5]]
// The strongest 60 cells: score, four regressions, cell number and 12 features.
function strongest(z){
 // Only decode boxes for the highest 60 scores. Insertion after ties preserves
 // raster order, which affects which box wins an equal-score clustering tie.
 const best=new Int32Array(60)
 let count=0
 for(let i=0;i<z.length;i+=5){
  const score=z[i]
  if(count===60&&score<=z[best[59]])continue
  let j=Math.min(count,59)
  while(j>0&&score>z[best[j-1]]){best[j]=best[j-1];j--}
  best[j]=i
  if(count<60)count++
 }
 const records=new Float32Array(count*RECORD)
 for(let n=0;n<count;n++){
  const i=best[n],k=i/5
  records.set(z.subarray(i,i+5),n*RECORD)
  records[n*RECORD+5]=k
  records.set(z.fm.subarray(k*12,k*12+12),n*RECORD+6)
 }
 return records
}
// Convert regressions relative to the anchor.
function hypotheses(z,U,s,ox=0,oy=0,maxWidth=1.35){
 const a=[]
 for(let i=0;i<z.length;i+=RECORD){
  const k=z[i+5]
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,z[i+4]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(maxWidth,z[i+3]))/2.25)
  const x=s*(k%(U-8)+1.5+ox+z[i+1])
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s,k,f:z.subarray(i+6,i+18)})
 }
 return a
}
// Each view produces a sequence of grids with a common image and origin.
// Geometry and decisions about the next view are shared between the
// synchronous and asynchronous engines.
function* viewLevels({w,h,minH,step=1.18,phase=[1,0,0],scales,rows}){
 const [factor,ox,oy]=phase
 if(!scales){
  scales=[]
  for(let s=minH*1.125/12*factor;s<h/9.6;s*=step)scales.push(s)
 }
 for(const s of scales){
  const size=gridSize(w,h,s,rows?Math.ceil(rows/s)+4:0)
  if(usable(size))yield {s,ox,oy,size}
 }
}
// Sample the grid of each level in JavaScript, for WebGPU and plain networks.
function* sampleLevels(levels,{p,w,h,f},gpu=false){
 f??=integral(p,w,h)
 for(const level of levels){
  const {s,ox,oy,size}=level
  yield {...level,g:layer(f,w,h,s,p,ox,oy,...size,gpu)}
 }
}
// Strongest cells per network. The second network shares two layers with the
// first. The third shares three and only runs on levels marked extra.
function* scanLevels(levels,image,first,second,third,observeB){
 const raster=rasterOf(image.p),others=level=>[second,level.extra?third:null]
 if(raster)for(const level of levels)yield [level,raster.kernels.scan(raster,level,[first,...others(level)],observeB)]
 else for(const {g,...level} of sampleLevels(levels,image))
  yield [level,first.pair(g,...others(level),observeB&&((a,W,H)=>observeB(a,W,H,level.s))).map(z=>z&&strongest(z))]
}
function cpuView(net,view){
 const raw=[]
 for(const [{s,ox,oy,size},[z]] of scanLevels(viewLevels(view),view,net.net))
  raw.push(...hypotheses(z,size[0],s,ox,oy))
 return raw
}
function runViews(net,steps){
 let item=steps.next()
 while(!item.done)item=steps.next(cpuView(net,item.value))
 return item.value
}
class BodyDetector{
 constructor(bytes){
  const {raw,length}=expandDetector(bytes)
  if(bytes.length>2570)throw Error('Model exceeds size limit')
  this.net=new GridNet(raw)
  const post=bytes.subarray(length)
  if(post.length===373){
   this.calibration=post.subarray(-6)
   if(!this.calibration[1])throw Error('Invalid size reference')
  }
  if(this.calibration||post.length===247||post.length===367){
   this.mix=post.subarray(this.calibration?-13:-7,this.calibration?-6:undefined)
   if(this.mix[0]<2||this.mix[0]>4||this.mix[1]<1||this.mix[1]>100)throw Error('Invalid grid parameters')
  }
  this.head=new PatchHead(this.mix?post.subarray(0,this.calibration?-13:-7):post)
 }
 raw(p,w,h,minH=64,step=1.18,flip=true,[factor,ox,oy]=[1,0,0],f){
  return cpuView(this,{p,w,h,minH,step,phase:[factor,ox,oy],f})
 }
 detect(...args){
  return runViews(this,this.views(...args))
 }
 *normalViews(p,w,h,minH,f,limit=.7,fast=false){
  const count=fast&&this.calibration?1:this.mix?.[0]||1
  const views=[]
  for(const phase of phases.slice(0,count)){
   const raw=yield {p,w,h,minH,phase,f}
   views.push(voteRank(this,raw,p,w,h,this.mix?-1.7:limit))
  }
  return views
 }
 *views(p,w,h,limit=.7,minH=64,fast=false,settings=null,onEmpty,onDetail,memo){
  const f=luminance(p,w,h)
  const views=memo?.normal?.[minH]??(yield* this.normalViews(p,w,h,minH,f,limit,fast))
  if(!this.mix)return views[0]
  if(!settings||minH>h)return this.combine(views,h,limit)
  const normal=this.combine(views,h,-Infinity)
  const all=yield* coverageSteps(this,p,w,h,normal,minH,fast,f,settings,views,onEmpty,onDetail,memo)
  return all.filter(b=>b.score>=limit)
 }
 combine(views,h,limit=.7){
  const [,overlap,weight,floor,cut,gain,scale]=this.mix
  const [boost=0,reference=45,fastCut,fastGain,fastScale,fastBoost]=this.calibration||[]
  const single=views.length===1
  const boxes=single?views[0]:fuse(views,overlap/100,weight/100,-floor/100)
  const ranked=peers(boxes,(single?fastGain:gain)/100,((single?fastScale:scale)-128)/100)
  // Partially offset the size penalty on distant pedestrians. Cap the
  // adjustment to avoid promoting arbitrarily small background details.
  const pivot=h*reference/100,shift=((single?fastCut:cut)-100)/100
  return ranked.map(b=>{
   const small=Math.max(0,Math.min(1,Math.log(pivot/b.h)))
   return {...b,score:b.score+(single?fastBoost:boost)/100*small-shift+.7}
  }).filter(b=>b.score>=limit).sort((a,b)=>b.score-a.score)
 }
 single(p,w,h,limit,minH,phase,f){
  const raw=this.raw(p,w,h,minH,1.18,true,phase,f)
  return voteRank(this,raw,p,w,h,limit)
 }
}
