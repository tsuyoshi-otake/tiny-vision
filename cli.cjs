// node cli.cjs [--v9 | --v10 | --v11 | --v12 | --v13 | --v14 | --v15 | --v16 | --v17 | --v18 | --v19 | --v20 | --v21 | --v22 | --v23 | --v24 | --v25 | --v26] frame.jpg [frame2.jpg ...]
// Each subsequent file advances a fixed 100ms (10fps). Reset between independent clips.
const fs=require('fs'),path=require('path'),sharp=require('sharp')
const versions=new Map([['--v9','3k-v9'],['--v10','3k-v10'],['--v11','3k-v11'],['--v12','5k-v12'],['--v13','5k-v13'],['--v14','5k-v14'],['--v15','5k-v15'],['--v16','5k-v16'],['--v17','5k-v17'],['--v18','5k-v18'],['--v19','5k-v19'],['--v20','5k-v20'],['--v21','5k-v21'],['--v22','5k-v22'],['--v23','5k-v23'],['--v24','5k-v24'],['--v25','5k-v25.3'],['--v26','5k-v26.2']])
async function input(){
 const args=process.argv.slice(2),files=args.filter(f=>!f.startsWith('--'))
 const flags=args.filter(f=>f.startsWith('--'))
 if(flags.length>1)throw Error('Choose a single model version')
 const version=versions.get(flags[0]||'--v26')
 if(!version)throw Error('Unknown option '+flags[0])
 if(!files.length)throw Error('Pass one image or a 10 fps sequence of images')
 const T=require('./release/tiny-vision-'+version+'.js')
 // v25.3 is a faster engine for the unchanged v25 weights.
 const bytes=fs.readFileSync(path.join(__dirname,'release','vision-'+version.replace('v25.3','v25').replace('v26.2','v26')+'.bin'))
 const net=new T(bytes)
 const pool=version==='5k-v26.2'?require('./photo-pool.cjs').createPool(bytes,{model:net}):null
 // Older releases default to additional output. Request detections only.
 const options=['5k-v13','5k-v14','5k-v15','5k-v16','5k-v17','5k-v18','5k-v19','5k-v20','5k-v21','5k-v22','5k-v23','5k-v24','5k-v25.3','5k-v26.2'].includes(version)?{}:{masks:false}
 try{
  for(const [i,f] of files.entries()){
   const {data,info:{width:w,height:h}}=await sharp(f).rotate().resize({width:1080,height:1080,fit:'inside',withoutEnlargement:true}).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   const objects=pool&&w*h>=128000?net.tracker.update(await pool.run(data,w,h),i*.1):
    net.run(data,w,h,{...options,time:i*.1})
   console.log(JSON.stringify({file:f,width:w,height:h,objects}))
  }
 }finally{await pool?.close()}
}
input().catch(e=>{console.error(e.message);process.exitCode=1})
