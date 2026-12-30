// node cli.cjs [--v9 | --v10] [--masks] frame.jpg [frame2.jpg ...]
// Each subsequent file advances a fixed 100ms (10fps). Reset between independent clips.
const fs=require('fs'),path=require('path'),sharp=require('sharp')
// Keep the experimental v9 CLI flag for reproducibility.
const version=process.argv.includes('--v10')?'v10':process.argv.includes('--v9')?'v9':'v11'
const T=require('./release/tiny-vision-3k-'+version+'.js')
const net=new T(fs.readFileSync(path.join(__dirname,'release','vision-3k-'+version+'.bin')))
async function input(){
 const args=process.argv.slice(2),files=args.filter(f=>!f.startsWith('--'))
 if(!files.length)throw Error('Pass one image or a 10 fps sequence of images')
 for(const [i,f] of files.entries()){
  const {data,info:{width:w,height:h}}=await sharp(f).rotate().resize({width:1080,height:1080,fit:'inside',withoutEnlargement:true}).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const out=net.run(data,w,h,{time:i*.1,masks:args.includes('--masks')})
  console.log(JSON.stringify({file:f,width:w,height:h,objects:out.map(({mask,...d})=>({...d,mask32x64:mask&&Buffer.from(mask).toString('base64')}))}))
 }
}
input().catch(e=>{console.error(e.message);process.exitCode=1})
