// v11: the person detector (including grid settings), then 496 mask weights
// and four mask settings. All coordinates use the top-left pixel origin.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||![2783,2825].includes(bytes.length))throw Error('Invalid TinyVision weights')
  this.mask=new HumanMask(bytes.subarray(-500))
  this.coverage=bytes.subarray(2260,-500)
  const c=this.coverage
  if(!c[0]||c[0]>=100||c[1]>100||!c[12]||c[12]>100||!c[14]||!c[15]||!c[16]||!c[17])throw Error('Invalid coverage settings')
  if(c.length>23&&(!c[23]||c[23]>100||c.subarray(24,28).includes(0)||!c[37]||c[37]>100||!c[41]))throw Error('Invalid context settings')
  this.person=new BodyDetector(bytes.subarray(0,2260),this.mask)
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,masks=true,threshold=.7,minHeight=64,time=null,fast=false,extended=!fast}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  const a=people?this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null):[]
  if(masks)for(const b of a)b.mask=this.mask.predict(p,w,h,b)
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
