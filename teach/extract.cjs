const fs=require('fs'),sharp=require('sharp'),dir=process.env.WORK||'/tmp/ped'
const {layer,integral,window448,bounds,iou}=Function(fs.readFileSync('teach/original.js','utf8')+';return {layer,integral,window448,bounds,iou}')()
const buf=Buffer.alloc(451*4096)
let seed=42
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
async function main(){
 let list=JSON.parse(fs.readFileSync(dir+'/set.json'))
 if(process.argv[2])list=JSON.parse(fs.readFileSync(dir+'/extra.json'))
 let fd=fs.openSync(dir+(process.argv[2]?'/extra.bin':'/train.bin'),'w'),k=0,n=0,p=0,pos=0
 function emit(o,i,j,cls,id){
  const z=k*451
  buf[z]=cls;buf.writeUInt16LE(id,z+1);window448(o,i,j,buf.subarray(z+3,z+451))
  if(++k>=4096){fs.writeSync(fd,buf);k=0}
  if(cls)p++
  n++
 }
 for(let [id,row] of list.entries()){
  if(!['train','extra'].includes(row.split))continue
  let {data,info:{width:w,height:h}}=await sharp(row.file).removeAlpha().ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const f=integral(data,w,h)
  for(let t of row.gt){
   if(t.h<42||t.w<t.h*.155||t.w>t.h*.88)continue
   for(let a=0;a<(row.split==='extra'?14:7);a++){
    let s=t.h/12*(.915+.17*rand()),r=(t.x+t.w/2)/s-1+rand()-.5,c=(t.y+t.h/2)/s-5+1.15*(rand()-.5)
    const i=Math.max(0,Math.floor(r)),j=Math.max(0,Math.floor(c))
    const o=layer(f,w,h,s,r-i,c-j)
    if(i+8<=o.U&&j+14<=o.V)emit(o,i,j,1,id)
   }
  }
  for(let s=(row.split==='extra'?52:66)/12;s<=h/11;s*=1.18){
   const o=layer(f,w,h,s)
   for(let j=1;j<=o.V-15;j++)for(let i=0;i<=o.U-8;i++){
    let b=bounds(o,i,j),over=0
    for(let t of row.gt)over=Math.max(over,iou(b,t))
    if(over<.28&&rand()<(row.split==='extra'?.65:.20))emit(o,i,j,0,id)
   }
  }
  if(++pos%25===0)console.log(pos,n,p)
 }
 fs.writeSync(fd,buf,0,k*451);fs.closeSync(fd)
 console.log('total',n,p)
}
main()
