const fs=require('fs');
const HumanMask=Function(fs.readFileSync(__dirname+'/mask.js','utf8')+';return HumanMask')();
const data=fs.readFileSync(0),hdr=data.length%8192,model=new HumanMask(data.slice(0,hdr)),mode=process.argv[2];
const per=Number(process.argv[3]),step=Math.floor(2048/per)
for(let i=hdr;i<data.length;i+=8192){
  const p=data.subarray(i,i+8192)
  if(mode==='sample'){
    const x=model.features(p),v=new Float32Array(per*69)
    for(let k=0;k<per;k++){
      const z=(((i-hdr)/8192+1)*1369+k*step)%2048
      v.set(x.subarray(z*68,z*68+68),69*k)
      v[69*k+68]=p[z*4+3]
    }
    process.stdout.write(Buffer.from(v.buffer))
  }else{
    const a=mode==='features'?model.features(p):model.predict(p,32,64,{x:0,y:0,w:32,h:64})
    process.stdout.write(Buffer.from(a.buffer))
  }
}
