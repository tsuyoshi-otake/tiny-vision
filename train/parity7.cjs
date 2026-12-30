const fs=require('fs'),root=process.env.T7||'/mnt/t7'
const {GridNet,expandDetector}=Function(['compress','simd','network'].map(k=>fs.readFileSync('person/'+k+'.js','utf8')).join('\n')+';return {GridNet,expandDetector}')()
const read=f=>fs.readFileSync(root+'/'+f)
const {raw}=expandDetector(read(process.argv[2]+'.bin'))
for(let simd of [true,false]){
 const net=new GridNet(raw,simd)
 let p=0,max=0,g=read('demo.out')
 for(let j of [0,1]){
  const x=net.run({m:read('demo.in').subarray(26*23*15*j,26*23*15*(j+1)),V:26,U:23})
  for(let i=0;i<x.length/5;i++){
   for(let v of [...x.subarray(5*i,5*i+5),...x.fm.subarray(i*12,i*12+12)]){
    max=Math.max(max,Math.abs(v-g.readFloatLE(p)))
    p+=4
   }
  }
 }
 console.log('SIMD',!!net.wasm,p/4,'max error',max)
 if(max>.0001||p!==g.length)throw Error('inference mismatch')
}
