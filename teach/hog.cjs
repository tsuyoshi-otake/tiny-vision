// Standalone offline teacher extraction. One positive view centered and two independently jittered per accepted person.
const fs=require('fs'),sharp=require('sharp'),dir=process.env.TEACH||'/tmp/teach',key=process.argv[2]
const txt=fs.readFileSync(__dirname+'/original.js','utf8')
const {layer,integral,window448,bounds,iou}=Function(txt+';return {layer,integral,window448,bounds,iou}')()
const small=Function(txt.replace('U=Math.ceil(w/s)+6,V=Math.ceil(h/s)+4','U=10,V=16')+';return layer')()
const buf=Buffer.alloc(451*4096)
let seed=797
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
async function main(){
 let list=JSON.parse(fs.readFileSync(dir+'/'+key+'.json'))
 let tmp=dir+'/'+key+'.bin.tmp',fd=fs.openSync(tmp,'w'),k=0,n=0,p=0,pos=0
 let mot=key.startsWith('mot')
 function emit(o,i,j,cls,id){
  const z=k*451
  buf[z]=cls;buf.writeUInt16LE(id+(mot?20000:1000),z+1);window448(o,i,j,buf.subarray(z+3,z+451))
  if(++k>=4096){fs.writeSync(fd,buf);k=0}
  if(cls)p++
  n++
 }
 for(let [id,row] of list.entries()){
  const {data,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const f=integral(data,w,h)
  for(let t of row.gt){
   for(let a=0;a<3;a++){
    let s=t.h/12*(a?.924+.152*rand():1),r=(t.x+t.w/2)/s-2+(a?rand()-.5:0),c=(t.y+t.h/2)/s-6+(a?rand()-.5:0)
    emit(small(f,w,h,s,r,c),1,1,1,id)
   }
  }
  const people=[...row.gt,...row.ignore]
  let trials=mot?32:100
  for(let u=0;u<2;u++){
   let s=(u?Math.min(h*.7,139+rand()*98):63+47*rand())/12
   const o=layer(f,w,h,s)
   if(o.U<8||o.V<16)continue
   const seen=new Set()
   for(let trial=0;trial<trials;trial++){
    let j=1+Math.floor((o.V-15)*rand()),i=Math.floor((o.U-7)*rand()),index=j*o.U+i
    if(seen.has(index))continue
    seen.add(index)
    let b=bounds(o,i,j)
    if(!people.some(t=>iou(b,t)>.22))emit(o,i,j,0,id)
   }
  }
  if(++pos%150===0)console.log(pos,n,p)
 }
 fs.writeSync(fd,buf,0,k*451);fs.closeSync(fd)
 console.log(key,'total',n,p)
 fs.renameSync(tmp,dir+'/'+key+'.bin')
}
main()
