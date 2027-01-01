// Up to four side networks share the frozen B convolutions. A group of
// four adjacent lanes belongs to one side, including its private inputs.
'use strict'
const assert=require('node:assert/strict')
const run=require('./native.node')

function check(a,n){
 assert.equal(a.length,n)
 assert(a.every(Number.isFinite))
}
function pack(net,sides){
 const a=new Float32Array(39*256+5*16+42*320+6*16+85+45*sides.length)
 let p=0
 for(let i=0;i<5;i++){
  const l=net.conv[i],k=i===4?3:9,c=i?16:15,d=i?20:15,o=i===4?8:4
  check(l.weights,k*c*16);check(l.bias,16)
  for(let t=0;t<k;t++){
   a.set(l.weights.subarray(t*c*16,(t+1)*c*16),p)
   p+=256 // descriptor channel 15 is padding
  }
  a.set(l.bias,p);p+=16
  for(let j=0;j<o;j+=4){
   for(const [slot,s] of sides.entries()){
    const {weights,bias}=s.layers[i]
    check(weights,k*d*o);check(bias,o)
    for(let t=0;t<k;t++)for(let b=0;b<d;b++){
     const from=(t*d+b)*o+j
     a.set(weights.subarray(from,from+4),p+(t*20+b)*16+4*slot)
    }
    a.set(bias.subarray(j,j+4),p+k*320+4*slot)
   }
   p+=k*320+16
  }
 }
 for(const [slot,s] of [net,...sides].entries()){
  const n=slot?40:80
  check(s.head,n);check(s.bias,5)
  a.set(s.head,p);p+=n
  a.set(s.bias,p);p+=5
 }
 assert.equal(p,a.length)
 return a
}

function createScan(net,sides){
 assert(Array.isArray(sides)&&sides.length)
 const groups=[]
 for(let i=0;i<sides.length;i+=4){
  const part=sides.slice(i,i+4)
  groups.push({n:part.length,weights:pack(net,part)})
 }
 let work=new Float32Array()
 return (grid,w,h,dense=false)=>{
  assert(Number.isInteger(w)&&Number.isInteger(h)&&w>=9&&h>=15&&w*h<=16000000)
  assert(grid instanceof Float32Array&&grid.length===16*w*h)
  assert.equal(typeof dense,'boolean')
  const count=(w-8)*(h-14),size=dense?count*13:Math.min(60,count)*18
  if(work.length<80*w*h)work=new Float32Array(80*w*h)
  const result=[]
  for(const {n,weights} of groups){
   const out=new Float32Array(size*n)
   run(grid,w,h,weights,n,work,out,dense)
   for(let i=0;i<n;i++)result.push(out.subarray(i*size,(i+1)*size))
  }
  return result
 }
}
module.exports={createScan}
