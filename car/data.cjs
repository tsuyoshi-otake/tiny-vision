const fs=require('node:fs')
const CarDetector=Function(fs.readFileSync(__dirname+'/car.js','utf8')+';return CarDetector')()
const root=process.argv[2]
const read=path=>{
  const b=fs.readFileSync(root+'/'+path+'.pgm')
  const [head,w,h]=/^P5\s+(\d+)\s+(\d+)\s+255\s/.exec(b.subarray(0,64).toString('latin1'))
  if(b.length!==head.length+w*h)throw Error(path)
  return [b.subarray(head.length),Number(w),Number(h)]
}
function train(){
  let state=17755
  const rand=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296)
  const rows=new Float32Array(1050*10*384)
  let i=0
  for(let id=0;id<1050;id++){
    const pos=id<550
    const [g]=read('TrainImages/'+(pos?'pos-'+id:'neg-'+(id-550)))
    for(let it=0;it<10;it++){
      const r=!it?1:pos?.91+.18*rand():.44+.58*rand()
      const dx=!it?0:(rand()-.5)*(pos?7:100*(1-r))
      const dy=!it?0:(rand()-.5)*(pos?5:40*(1-r))
      rows.set(feature(g,r,dx,dy),i);i+=384
    }
  }
  process.stdout.write(Buffer.from(rows.buffer))
}
function feature(g,r,dx,dy){
  const a=CarDetector.sample(g,100,40,96,40,r,49.5-47.5*r+dx,19.5*(1-r)+dy)
  const f=CarDetector.hog(a,96,40)
  const v=new Float32Array(384)
  let i=0
  for(let y=4;y<36;y+=8)for(let x=0;x<48;x+=8)for(let k=0;k<16;k++){
    const p=y*96
    v[i++]=f[p+4*x+k]+f[p+4*(88-x)+((8-k)&15)]
  }
  return v
}
function mine(){
  const w=new Float64Array(new Uint8Array(fs.readFileSync(0)).buffer)
  let state=8330
  const rand=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296)
  const rows=new Float32Array(1050*4*384)
  let i=0
  for(let id=0;id<1050;id++){
    const pos=id<550
    const [g]=read('TrainImages/'+(pos?'pos-'+id:'neg-'+(id-550)))
    const pairs=[]
    for(let it=0;it<24;it++){
      const r=pos?.29+.25*rand():.48+.52*rand()
      const dx=(rand()-.5)*100*(1-r)
      const dy=(rand()-.5)*40*(1-r)
      const v=feature(g,r,dx,dy)
      let score=0
      for(let j=0;j<w.length;j++)score+=v[j]*w[j]
      pairs.push([score,v])
    }
    for(const [,v] of pairs.sort((a,b)=>b[0]-a[0]).slice(0,4)){
      rows.set(v,i);i+=384
    }
  }
  process.stdout.write(Buffer.from(rows.buffer))
}
if(process.argv[3]==='train')train()
if(process.argv[3]==='mine')mine()
module.exports={read,CarDetector}
