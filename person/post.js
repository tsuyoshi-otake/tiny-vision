// Group grid predictions. Every element has x,y,w,h (top-left boxes), score, s and 12-D f.
function cluster(raw,W,H,cap=15,local=0,sorted=false){
 // Keep the caller's list intact while compacting survivors in place.
 const z=sorted?raw.slice():raw.slice().sort((a,b)=>b.score-a.score)
 if(z.length>350)z.length=350
 const out=[]
 while(z.length&&out.length<cap){
  const b=z[0],bx=b.x+b.w,by=b.y+b.h
  let x=0,y=0,w=0,h=0,t=0
  for(let e of z){
   if(e.x>=bx||e.x+e.w<=b.x||e.y>=by||e.y+e.h<=b.y)continue
   const u=iou(e,b)
   if(u>.45){
    const k=Math.exp(4*(e.score-b.score))*u**3
    t+=k;x+=k*(e.x+e.w*.5);y+=k*(e.y+e.h*.5);w+=k*e.w;h+=k*e.h
   }
  }
  // The optional suppression pass keeps the strongest cell's geometry.
  if(local){x=b.x+b.w*.5;y=b.y+b.h*.5;w=b.w;h=b.h}
  else{x/=t;y/=t;w/=t;h/=t}
  const d={x:x-.5*w,y:y-.5*h,w,h,cx:x,cy:y,label:'person'}
  const scale=new Map()
  let count=0
  const q=new Float64Array(12),qq=new Float64Array(12)
  let g=0,dx=0,dy=0,dh=0,dr=0,dl=0,ds=0,as=0,sx=0,sy=0,tw=0,spread=0,peak=0,left=0,right=0,up=0,down=0
  const x1=d.x+d.w,y1=d.y+d.h
  for(let e of z){
   const u=e.x>=x1||e.x+e.w<=d.x||e.y>=y1||e.y+e.h<=d.y?0:iou(e,d)
   if(u>=.4){
    const a=e.score-b.score,v=Math.exp(a)*u**3
    if(v>(scale.get(e.s)||0))scale.set(e.s,v)
    const k=Math.exp(2*a)*u**2
    const rx=(e.x+e.w*.5-x)/w,ry=(e.y+e.h*.5-y)/h
    const rz=Math.log(e.s*12/h)
    g+=k;dx+=k*rx*rx;dy+=k*ry*ry;dh+=k*Math.log(e.h/h)**2;dr+=k*Math.log(e.w*h/e.h/w)**2
    dl+=k*a;ds+=k*rz*rz;as+=k*rz
    sx+=k*rx*rz;sy+=k*ry*rz;tw+=k*k;spread+=k*(1-u);peak+=k*u**6
    left+=k*(rx<-.04);right+=k*(rx>.04);up+=k*(ry<-.025);down+=k*(ry>.025)
    if(e.f)for(let j=0;j<12;j++){q[j]+=e.f[j]*k;qq[j]+=e.f[j]*e.f[j]*k}
   }
   if(u<(local||.35)&&e!==b)z[count++]=e
  }
  z.length=count
  if(!(g>0)||!scale.size||!(tw>0))continue
  let support=0,sharp=0
  for(let v of scale.values()){support+=v;sharp+=v*v}
  const S=Math.log(Math.max(.001,support)),T=Math.log(t)
  const lr=Math.log(h/H/.4),cy=Math.abs(y/H-.55)
  const la=Math.log(w/h/.37),top=d.y/H,bot=(d.y+h)/H
  const edge=Math.min(d.x,W-d.x-w)/h
  d.pre=b.score+S+.2*lr-.5*cy+.12*T
  d.xf=[b.score,S,T,d.pre,lr,cy*4,Math.abs(x/W-.5)*3,(y/H-.5)*3,
   Math.log(h/160),la*3,Math.abs(la)*3,Math.min(0,la)*4,
   Math.min(edge,.1)*10,Math.min(top,.1)*10,Math.min(1-bot,.1)*10,Math.abs(bot-.8)*3,
   Math.log(b.s*12/h)*6,Math.abs(Math.log(b.s*12/h))*6,Math.abs(b.x+b.w*.5-x)/w*20,Math.abs(b.y+b.h*.5-y)/h*30,
   Math.log(g),scale.size/4,sharp/support,Math.log(g*g/tw),
   Math.sqrt(dx/g)*10,Math.sqrt(dy/g)*15,Math.sqrt(dh/g)*8,Math.sqrt(dr/g)*6,
   dl/g*2,Math.sqrt(ds/g)*6,as/g*8,sx/g*100,sy/g*100,
   spread/g*5,peak/g*4,Math.min(left,right)/g*5,Math.min(up,down)/g*5,
   Math.abs(left-right)/g*3,Math.abs(up-down)/g*3,Math.log(t/g)*2]
  for(let j=0;j<12;j++)d.xf.push(q[j]/g*3)
  for(let j=0;j<12;j++)d.xf.push(Math.sqrt(Math.max(0,qq[j]/g-(q[j]/g)**2))*6)
  out.push(d)
 }
 for(let d of out){
  let mass=0,head=0,feet=0,any=0,same=0,center=0,upper=0,lower=0
  let large=0,small=0,near=0,all=0,num=0,ov=0,max=-3
  for(let e of out){
   if(e===d)continue
   max=Math.max(max,e.pre);num+=e.pre>d.pre
   const span=Math.max(d.h,e.h),dx=Math.abs(d.cx-e.cx)/span,dy=(d.cy-e.cy)/span,rel=Math.log(d.h/e.h)
   const m=1/(1+Math.exp(4*(1-e.pre)))
   const a=1/(1+Math.exp(3*(.25-e.pre)))
   all+=a;any+=m
   ov+=a*iou(e,d)
   if(dx<.22){
    center+=a
    upper+=a*(dy>.15)
    lower+=a*(dy<-.15)
    large+=a*(rel<-.35)
    small+=a*(rel>.35)
   }else{
    const dh=(d.h-e.h)/span
    mass+=Math.exp(-100*dy*dy-rel*rel)*m
    head+=Math.exp(-50*(dy-.45*dh)**2-rel*rel)*a
    feet+=Math.exp(-50*(dy+.45*dh)**2-rel*rel)*a
    same+=a*Math.exp(-6*rel*rel)
    near+=a*Math.exp(-2*dx*dx-10*dy*dy)
   }
  }
  d.score=d.pre+.4*Math.log1p(mass)
  d.xf.push(Math.log1p(mass),Math.log1p(head),Math.log1p(feet),Math.log1p(same),
   Math.log1p(near),Math.log1p(any),Math.log1p(all),Math.log1p(center),
   Math.log1p(upper),Math.log1p(lower),Math.log1p(large),Math.log1p(small),
   Math.log1p(ov)*2,Math.log1p(num),max,d.pre-max,d.score)
 }
 out.sort((a,b)=>b.score-a.score)
 for(let i=0;i<out.length;i++){
   const d=out[i]
   d.xf.push(+(i===0),Math.log1p(i),d.score-out[0].score)
   if(i===0)d.score+=.6
 }
 return out
}
function appearance(d,p,W,H){
 const raster=rasterOf(p)
 if(raster){
  d.xf.push(...raster.kernels.appearance(raster,d))
  return d.xf
 }
 const g=[]
 for(let j=0;j<16;j++){
  const a=[]
  for(let i=0;i<10;i++){
   const q=[0,0,0]
   for(let v=0;v<2;v++)for(let u=0;u<2;u++){
    const x=Math.min(W-1,Math.max(0,Math.floor(d.cx+d.w*(i+u*.5-4.75)/6)))
    const y=Math.min(H-1,Math.max(0,Math.floor(d.y+d.h*(j+v*.5-1.75)/12)))
    const k=(x+y*W)*4
    for(let c=0;c<3;c++)q[c]+=p[k+c]*.25
   }
   a.push(q)
  }
  g.push(a)
 }
 function dist(a,b){return Math.log1p((Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])+Math.abs(a[2]-b[2]))/60)}
 for(let k=0;k<4;k++){
  let mirror=0,inner=0,outer=0,edge=0,tex=0,red=0
  for(let j=k*3+2;j<k*3+5;j++){
   let a=g[j]
   mirror+=dist(a[3],a[6])+dist(a[4],a[5])
   inner+=dist(a[0],a[4])+dist(a[5],a[9])
   outer+=dist(a[0],a[9])
   edge+=dist(a[1],a[2])+dist(a[7],a[8])
   tex+=dist(a[4],g[j+1][4])+dist(a[5],g[j+1][5])
   red+=a[4][0]+a[5][0]-a[4][2]-a[5][2]
  }
  d.xf.push(mirror/3,inner/3,outer/1.5,edge/3,tex/3,red/240)
 }
 return d.xf
}
// 2 x (108 signed int4 weights + three half precision calibration values).
class PostHead {
 constructor(bytes,threshold=.8){
  if(![120,240,300].includes(bytes.length))throw Error('Invalid post weights')
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
  function half(k){
   const a=v.getUint16(k,true),e=(a>>10)&31,m=a&1023
   return (a&32768?-1:1)*(e?2**(e-15)*(1+m/1024):m*2**-24)
  }
  this.units=[]
  this.threshold=threshold
  for(let offset=0;offset<bytes.length;offset+=60){
   const w=new Int8Array(108)
   for(let i=0;i<108;i++){
    const z=(bytes[offset+(i>>1)]>>(4*(i&1)))&15
    w[i]=z>=8?z-16:z
   }
   this.units.push({w,scale:half(offset+54),bias:half(offset+56),out:half(offset+58)})
  }
 }
 predict(x){
  let value=0
  for(let m of this.units){
   let s=0
   for(let j=0;j<108;j++)s+=m.w[j]*x[j]
   value+=Math.tanh(s*m.scale+m.bias)*m.out
  }
  return value
 }
 detect(raw,p,W,H,limit=.7){
  const out=[]
  for(let d of cluster(raw,W,H)){
   const score=this.predict(appearance(d,p,W,H))+.7-this.threshold
   if(score>=limit)out.push({x:d.x,y:d.y,w:d.w,h:d.h,score,pad:d.xf[65]<Math.LN2?d.w/32:0,label:'person'})
  }
  return out.sort((a,b)=>b.score-a.score)
 }
}
