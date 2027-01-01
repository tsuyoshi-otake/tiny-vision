// Persistent little-endian RGBA stream. Time from request write through
// receipt of the entire response, including the pipe transfers in both directions.
'use strict'
const {spawn}=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict')

function detector(exe){
 const child=spawn(path.resolve(exe),[],{stdio:['pipe','pipe','inherit']})
 const input=child.stdin,output=child.stdout[Symbol.asyncIterator]()
 const closed=new Promise(resolve=>child.once('close',(code,signal)=>resolve({code,signal})))
 let failure,buffer=Buffer.alloc(0)
 child.on('error',err=>{failure=err})
 input.on('error',err=>{failure=err;child.kill('SIGKILL')})
 async function take(size){
  while(buffer.length<size){
   const {done,value}=await output.next()
   if(done)throw failure||Error('Incomplete response from '+exe)
   buffer=buffer.length?Buffer.concat([buffer,value]):value
  }
  const chunk=buffer.subarray(0,size)
  buffer=buffer.subarray(size)
  return chunk
 }
 async function run(data,w,h){
  const header=Buffer.allocUnsafe(8)
  header.writeUInt32LE(w);header.writeUInt32LE(h,4)
  const start=process.hrtime.bigint()
  input.write(header);input.write(data)
  const count=(await take(4)).readInt32LE()
  assert(count>=0&&count<=256,'Invalid detection count '+count)
  const bytes=await take(count*20)
  const ns=Number(process.hrtime.bigint()-start)
  assert.equal(buffer.length,0,'Trailing data')
  const boxes=[]
  for(let j=0;j<count;j++){
   const [x,y,bw,bh,score]=[0,4,8,12,16].map(offset=>bytes.readInt32LE(j*20+offset))
   assert(bw>0&&bh>0,'Invalid box')
   assert(!j||score<=boxes[j-1].score,'Detector boxes must be sorted by descending score')
   boxes.push({x,y,w:bw,h:bh,score})
  }
  return {boxes,ns}
 }
 async function finish(){
  input.end()
  assert((await output.next()).done,'Unexpected output at EOF')
  const {code,signal}=await closed
  if(failure)throw failure
  assert.equal(code,0,'Detector exit '+(signal||code))
 }
 return {run,finish,kill:()=>child.kill('SIGKILL')}
}

module.exports={detector}
