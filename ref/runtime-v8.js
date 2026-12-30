// All coordinates are in pixels, top left origin. Input is tightly packed RGBA.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||bytes.length>3070||bytes.length<1000)throw Error('Invalid TinyVision weights')
  this.mask=new HumanMask(bytes.subarray(-772,-276))
  this.person=new BodyDetector(bytes.subarray(0,-772),this.mask)
  this.car=new CarDetector(bytes.subarray(-276,-76))
  this.portrait=new Portrait(bytes.subarray(-76))
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,cars=false,masks=true,threshold=.7,minHeight=64,time=null}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  const a=people?this.person.detect(p,w,h,threshold,minHeight):[]
  if(masks)for(let b of a)b.mask=this.mask.predict(p,w,h,b)
  if(cars)a.push(...this.car.detect(p,w,h))
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
