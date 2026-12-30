const fs=require('fs'),sharp=require('sharp')
const dir=process.env.T6,read=f=>fs.readFileSync(f)
sharp.concurrency(1);sharp.cache(false)
const lib=['person/grid','person/post','person/patchrank','person/refine','person/rerank','person/vote','mask/mask'].map(k=>read(k+'.js').toString()).join('\n')
const {PatchHead,HumanMask,voteRank,iou}=Function(lib+';return {PatchHead,HumanMask,voteRank,iou}')()
const mask=new HumanMask(read('mask/mask.bin'))
const nets=process.argv.slice(2).map(a=>{const [file,t,s]=a.split(',');const head=new PatchHead(read(file));head.threshold=+t;return {file,t:+t,head,mask,strength:+s,rows:[]}})
function report(net) {
 let values=[]
 for(let i=-12;i<=32;i++){
  let threshold=i/20,tp=0,fp=0,bg=0,photos=0
  for(let {b,gt,ig,empty} of net.rows){
   let seen=new Set,hits=0
   for(let d of b){
    if(d.score<threshold)break
    if(empty){hits++;continue}
    let found=-1,high=.5
    gt.forEach((g,i)=>{const u=iou(d,g);if(!seen.has(i)&&u>=high){high=u;found=i}})
    if(found>=0){seen.add(found);tp++}
    else if(!ig.some(g=>iou(g,d)>=.5))fp++
   }
   photos+=+(hits>0);bg+=hits
  }
  values.push([threshold,200*tp/(790+tp+fp),200*tp/(790+tp+fp+bg),tp,fp,photos,bg].map(x=>+x.toFixed(3)))
 }
 console.log(net.file,net.t,net.strength,'default',values[26].join(' '),'peak',values.sort((a,b)=>b[1]-a[1])[0].join(' '),'bgpeak',values.sort((a,b)=>b[2]-a[2])[0].join(' '))
 const dest=dir+'/'+net.file.split('/').pop()+'.s'+net.strength
 fs.writeFileSync(dest+'.json',JSON.stringify(net.rows))
 fs.writeFileSync(dest+'.log',values.map(x=>x.join(' ')).join('\n')+'\n')
}
;(async()=>{
 for(const key of ['dev4','dev','dev5','bgdev6']){
  const k=dir+'/'+key+'-0',inp=fs.openSync(k+'.raw','r'),u=Buffer.alloc(350*18*4),z=new Float32Array(u.buffer,u.byteOffset,u.byteLength/4)
  const rows=fs.readFileSync(k+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
  for(let r of rows){
   const W=r.width,H=r.height,p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer(),a=[]
   if(fs.readSync(inp,u)!==u.length)throw Error('short')
   for(let j=0;j<r.count*18;j+=18){
    const w=z[j+2],h=z[j+3]
    a.push({x:z[j]-.5*w,y:z[j+1]-.5*h,w,h,score:z[j+4],s:z[j+5]/12,f:z.slice(j+6,j+18)})
   }
   for(const net of nets)net.rows.push({gt:r.gt,ig:r.ignore,empty:key==='bgdev6',b:voteRank(net,a,p,W,H,-1.7)})
  }
  fs.closeSync(inp);console.log(key)
 }
 nets.forEach(report)
})()
