// Verify one candidate with the frozen v25.3 networks, before clustering.
// A 13x19 grid yields 25 neighbouring 9x15 receptive fields per network.
// Even the smallest local grid is scanned at full size, with edge replication.
'use strict'
const {Model,original,api}=require('../wide26/trace.cjs')
const size=[13,19],steps=[1/1.18,1,1.18]
const clip=x=>Math.max(-5,Math.min(5,x))

// In this second view the box fills the nominal 0.37 x 1 anchor. Use a
// fixed-size bilinear crop, so cost does not grow with box or image size.
function crop(p,w,h,b,out){
 const W=65,H=95
 const sx=b.w/(60*.37),sy=b.h/60
 const cx=b.x+b.w/2,cy=b.y+b.h/2
 for(let j=0,i=0;j<H;j++){
  const y=Math.max(0,Math.min(h-1,cy+(j-47)*sy-.5)),t=Math.floor(y),v=y-t
  const offset=t+1<h?4*w:0
  for(let k=0;k<W;k++,i+=4){
   const x=Math.max(0,Math.min(w-1,cx+(k-32)*sx-.5)),l=Math.floor(x),u=x-l
   const a=4*(t*w+l),r=l+1<w?a+4:a
   for(let c=0;c<3;c++){
    const top=p[a+c]*(1-u)+p[r+c]*u
    const bottom=p[a+c+offset]*(1-u)+p[r+c+offset]*u
    out[i+c]=Math.round(top*(1-v)+bottom*v)
   }
   out[i+3]=255
  }
 }
}

// Use the mean responses across scales, retaining the spatial peak in
// the central 3x3. A high outer-ring score suggests an offset or fragment.
function spatial(z){
 let centre=-Infinity,ring=-Infinity
 for(let i=0;i<z.length;i+=18){
  const k=z[i+5],x=k%5,y=Math.floor(k/5)
  if(x>0&&x<4&&y>0&&y<4)centre=Math.max(centre,z[i])
  else ring=Math.max(ring,z[i])
 }
 return [centre,centre-ring]
}

function createProbe(){
 const model=new Model(original),k=model.kernels
 if(!k)throw Error('WebAssembly SIMD required')
 // scan shares two layers across all networks, and a third between A and person.
 const nets=[...model.grids,model.person.net]
 const widths=[model.config[17]/100,model.config[15]/100,1.35]
 let active
 function allocate(w,h){
  return {w,h,pixels:k.alloc(4*w*h),integral:k.alloc(4*(w+1)*(h+1)+16),summed:false}
 }
 return (p,w,h)=>{
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||p.length!==4*w*h)
   throw Error('Expected RGBA pixels')
  let image,warp
  function attach(){
   k.end()
   image=allocate(w,h)
   warp=allocate(65,95)
   k.bytes(image.pixels,p.length).set(p)
   active=attach
  }
  return b=>{
   if(!(b.w>0&&b.h>0&&[b.x,b.y,b.w,b.h].every(Number.isFinite)))throw Error('Expected a valid box')
   if(active!==attach)attach()
   const scores=[0,0,0]
   let agreement=0,contrast=0,normal=0
   for(const factor of steps){
    const s=Math.max(1,b.h*factor/12),ox=(b.x+.5*b.w)/s-3.5,oy=(b.y+.5*b.h)/s-7.5
    const scans=k.scan(image,{s,ox,oy,size},nets)
    for(let i=0;i<scans.length;i++){
     const z=scans[i],[peak,gap]=spatial(z)
     scores[i]+=peak
     contrast+=gap
     // The first record is the strongest cell anywhere in this 5x5 grid.
     const [box]=api.hypotheses(z.subarray(0,18),size[0],s,ox,oy,widths[i])
     agreement+=api.iou(box,b)
    }
   }
   crop(p,w,h,b,k.bytes(warp.pixels,4*warp.w*warp.h))
   warp.summed=false
   for(const z of k.scan(warp,{s:5,ox:3,oy:2,size},nets))normal+=spatial(z)[0]
   return [clip(scores[2]/3),clip(scores[0]/3),clip(scores[1]/3),agreement/9,clip(contrast/9),clip(normal/3)]
  }
 }
}
module.exports={createProbe}
