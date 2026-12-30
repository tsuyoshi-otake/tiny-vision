// v15 retains the v13 detector, then adds two grids and their classifiers.
// Coordinates use the top-left pixel origin.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||bytes.length!==4950)throw Error('Invalid TinyVision weights')
  this.coverage=bytes.subarray(2260,3045)
  const c=this.coverage
  if(!c[0]||c[0]>=100||c[1]>100||!c[12]||c[12]>100||!c[14]||!c[15]||!c[16]||!c[17])throw Error('Invalid coverage settings')
  if(!c[23]||c[23]>100||c.subarray(24,28).includes(0)||!c[37]||c[37]>100||!c[41])throw Error('Invalid context settings')
  const learned=c.subarray(65)
  const view=new DataView(learned.buffer,learned.byteOffset,learned.byteLength)
  for(const [off,end] of [[48,68],[679,695]]){
   for(let i=off;i<end;i+=4){
    const v=view.getFloat32(i,true)
    if(!Number.isFinite(v)||((i===48||i>=679&&i<691)&&v<=0))throw Error('Invalid classifier scale')
   }
  }
  const config=learned.subarray(695)
  if(config[0]<50||config[1]<50||!config[3]||config[3]>100||config[24]>120||
     config.subarray(4,10).some((lo,i)=>lo+256*config[i+10]<80))
   throw Error('Invalid detail settings')
  this.person=new BodyDetector(bytes.subarray(0,2260))
  this.grids=alternateGrids(bytes,bytes.subarray(3045,4230))
  this.rank=bytes.subarray(4230,4560)
  this.headWeights=bytes.subarray(4560,4932)
  this.config=bytes.subarray(4932)
  const v=this.config
  if(v[0]<25||v[1]<110||!v[2]||v[2]>100||!v[3]||v[3]>120||
     v[8]<25||v[9]<25||v[10]>=v[11]||v[11]>100||!v[12]||!v[13]||!v[14]||v[14]>64||v[15]<135||v[17]<135)
   throw Error('Invalid scale settings')
  for(const [data,offset] of [[this.rank.subarray(0,165),153],[this.rank.subarray(165),153],[this.headWeights,360]]){
   const view=new DataView(data.buffer,data.byteOffset,data.length)
   for(let i=offset;i<data.length;i+=4){
    const q=view.getFloat32(i,true)
    if(!Number.isFinite(q)||(i<data.length-4&&q<=0))throw Error('Invalid classifier scale')
   }
  }
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,threshold=.7,minHeight=64,time=null,fast=false,extended=!fast}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  let a=[]
  if(people){
   if(fast&&!extended&&minHeight===64)a=smallVideo(this.person,p,w,h,threshold,this.config)
   else if(!fast&&extended&&minHeight<=64&&minHeight<=h&&w*h<=this.config[3]*10000){
    const boxes=this.person.detect(p,w,h,-Infinity,minHeight,false,this.coverage)
    a=scaleAdditions(this,p,w,h,boxes).filter(b=>b.score>=threshold)
   }else a=this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null)
  }
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
