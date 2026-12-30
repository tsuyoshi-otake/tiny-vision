const fs=require('fs'),sharp=require('sharp')
const root=process.env.SDK||require('node:path').resolve(__dirname,'../..'),dir=process.env.CACHE||'/mnt/t8/v7',read=f=>fs.readFileSync(root+'/'+f)
sharp.concurrency(1);sharp.cache(false)
const lib=['person/grid','person/post','person/patchrank','person/refine','person/rerank','mask/mask'].map(k=>read(k+'.js').toString()).join('\n')
const {PatchHead,HumanMask,voteRank}=Function(lib+'\n'+fs.readFileSync('vote.js','utf8')+';return {PatchHead,HumanMask,voteRank}')()
const bytes=read('ref/vision-3k-v7.bin').subarray(1887,2127)
const head=new PatchHead(bytes),mask=new HumanMask(read('mask/mask.bin')),net={head,mask,strength:head.strength}
console.log('threshold',head.threshold,'strength',net.strength)
async function main(){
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
   const b=voteRank(net,a,p,W,H,.7,!!process.env.FAST)
   fs.appendFileSync(output,JSON.stringify({key,W,H,gt:r.gt,ig:r.ignore,b})+'\n')
  }
  fs.closeSync(inp);console.error(key,new Date().toISOString(),Math.round(process.memoryUsage().rss/1048576))
 }
}
const output='vote'+(process.env.FAST?'Fast':'')+'.jsonl'
fs.writeFileSync(output,'')
main()
