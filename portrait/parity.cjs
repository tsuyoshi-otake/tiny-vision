const fs=require('node:fs');
const Portrait=Function(fs.readFileSync(__dirname+'/portrait.js','utf8')+';return Portrait;')();
const p=new Portrait(fs.readFileSync(process.argv[2]||__dirname+'/portrait.bin'));
const frameSize=256*256*4;
let buf=Buffer.alloc(frameSize), i=0;
process.stdin.on('data',chunk=>{
 let j=0;
 while(j<chunk.length){
  const n=Math.min(frameSize-i,chunk.length-j);
  chunk.copy(buf,i,j,j+n);i+=n;j+=n;
  if(i===frameSize){process.stdout.write(p.predict(buf,256,256)+'\n');i=0;}
 }
});
process.stdin.on('end',()=>{if(i)throw Error('partial frame')});
