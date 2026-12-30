const phases=[[1,0,0],[1/Math.sqrt(1.18),.5,-.5],[1.18**-.25,-.5,.25],[1.18**.25,.25,.5]]
// Convert regressions relative to the anchor and keep the strongest hypotheses per level.
function cells(z,U,s,ox=0,oy=0,stretch=1) {
 const a=[]
 for(let i=0,k=0;i<z.length;i+=5,k++){
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,z[i+4]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(1.35,z[i+3]))/2.25)*stretch
  const x=s*(k%(U-8)+1.5+ox+z[i+1])*stretch
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s,k})
 }
 const selected=a.sort((a,b)=>b.score-a.score).slice(0,60)
 for(let b of selected)b.f=z.fm.slice(b.k*12,b.k*12+12)
 return selected
}
class BodyDetector{
 constructor(bytes,mask){
  const {raw,length}=expandDetector(bytes)
  if(bytes.length>2298)throw Error('Model exceeds size limit')
  this.net=new GridNet(raw)
  const post=bytes.subarray(length)
  if(post.length===247||post.length===367){
   this.mix=post.subarray(-7)
   if(this.mix[0]<2||this.mix[0]>4||this.mix[1]<1||this.mix[1]>100)throw Error('Invalid grid parameters')
  }
  this.head=new PatchHead(this.mix?post.subarray(0,-7):post)
  this.mask=mask
  this.strength=this.head.strength
 }
 raw(p,w,h,minH=64,step=1.18,flip=true,[factor,ox,oy]=[1,0,0]){
  const f=integral(p,w,h),raw=[]
  for(let s=minH*1.125/12*factor;s<h/9.6;s*=step){
    const g=layer(f,w,h,s,p,ox,oy)
    if(g.U<9||g.V<15)continue
    raw.push(...cells(this.net.run(g,flip),g.U,s,ox,oy))
  }
  return raw
 }
 detect(p,w,h,limit=.7,minH=64){
  if(!this.mix)return this.single(p,w,h,limit,minH)
  const [n,overlap,weight,floor,cut,gain,scale]=this.mix
  const views=phases.slice(0,n).map(phase=>this.single(p,w,h,-1.7,minH,phase))
  return peers(fuse(views,overlap/100,weight/100,-floor/100),gain/100,(scale-128)/100).map(b=>({...b,score:b.score-(cut-100)/100+.7})).filter(b=>b.score>=limit)
 }
 single(p,w,h,limit,minH,phase){
  const raw=this.raw(p,w,h,minH,1.18,true,phase)
  return voteRank(this,raw,p,w,h,limit)
 }
}
