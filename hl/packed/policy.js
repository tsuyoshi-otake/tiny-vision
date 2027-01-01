// T27H. The existing 30-byte settings area is now 26 bytes of losslessly
// packed photo settings followed by 4 bytes of executable order parameters.
// This file is inlined into the JS bundle. No file I/O or training code.
function readPhotoSettings(b){
 let bit=0
 function get(width){
  const offset=4839+(bit>>>3), shift=bit&7
  bit+=width
  return ((b[offset]|b[offset+1]<<8)>>>shift)&((1<<width)-1)
 }
 // The original decoder admits exactly two ratios, 37 and 74.
 const settings=[get(1)?74:37,1+get(6),1+get(6)]
 const tail=[get(7),get(7),get(7),get(8),get(8),get(7),get(7)]
 for(let i=0;i<4;i++)settings.push(get(8),get(8),get(6),24+get(6),get(8))
 settings.push(...tail)
 const cut=get(10),dx=get(1),dy=get(1),shift=get(4)
 // Each branch contains an actual permutation, not an index into a policy
 // table stored in the runtime. Validate it before starting any workers.
 function permutation(){
  const order=[]
  for(let i=0;i<4;i++)order.push(1+get(2))
  if(new Set(order).size!==4)throw Error('Invalid T27H order')
  return order
 }
 const left=permutation(),right=permutation()
 if(bit!==240||dx+dy!==1||cut>1020)throw Error('Invalid T27H feature')
 return {settings,policy:{cut,dx,dy,shift,left,right}}
}

// Only arithmetic and scheduling live here. The input direction, sample
// count, decision threshold and both orders are data supplied by the model.
function photoOrder(p,w,h,policy){
 const {cut,dx,dy,shift,left,right}=policy
 if(w<2||h<2)return left
 const step=4*(dx+w*dy),n=1<<shift
 let sum=0
 for(let i=1;i<=n;i++){
  const u=Math.imul(i,0x9e3779b1)>>>0
  const j=4*((u>>>16)%(h-1)*w+(u&65535)%(w-1)),k=j+step
  sum+=Math.abs(p[j]+2*p[j+1]+p[j+2]-p[k]-2*p[k+1]-p[k+2])
 }
 return (sum>>>shift)<=cut?left:right
}
