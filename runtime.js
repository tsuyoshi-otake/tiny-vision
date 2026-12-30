// v13 contains the person detector and its grid and scoring settings.
// Coordinates use the top-left pixel origin.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||bytes.length!==3045)throw Error('Invalid TinyVision weights')
  this.coverage=bytes.subarray(2260)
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
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,threshold=.7,minHeight=64,time=null,fast=false,extended=!fast}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  const a=people?this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null):[]
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
