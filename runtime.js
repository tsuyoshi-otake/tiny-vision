// v24 adds a photo-only check for separate people in overlapping boxes.
// Coordinates use the top-left pixel origin.
class TinyVision{
 constructor(input){
  if(!(input instanceof Uint8Array)||input.length!==4917)throw Error('Invalid TinyVision weights')
  // A second person must have independent support and a retained neighbour.
  const pair=this.pair=input.subarray(-85)
  const pairView=new DataView(pair.buffer,pair.byteOffset,pair.byteLength)
  if(!Number.isFinite(pairView.getFloat32(74,true))||pairView.getFloat32(74,true)<=0||
     !Number.isFinite(pairView.getFloat32(78,true))||!pair[82]||pair[82]>=100||
     !pair[83]||pair[83]>=100||!pair[84]||pair[84]>100)
   throw Error('Invalid overlap settings')
  input=input.subarray(0,-85)
  // Video A-grid level stride, minimum group size, and agreement margin.
  const video=this.video=input.subarray(-3)
  if(!video[0]||!video[1]||video[2]>100)throw Error('Invalid video settings')
  // Minimum number of base detections and shared cutoff for the
  // small-person and weak-evidence checks at the standard setting.
  const scene=this.scene=input.subarray(-5,-3)
  if(!scene[0]||!scene[1]||scene[1]>=100)throw Error('Invalid scene settings')
  input=input.subarray(0,-5)
  const bytes=expand21(input.subarray(0,-106))
  const c=this.coverage=new Uint8Array(785)
  c.set(bytes.subarray(2260,2393))
  c.set(unpackRank(bytes.subarray(2393,2943),611,16),133)
  c.set(bytes.subarray(2943,2968),760)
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
  this.grids=alternateGrids(bytes,bytes.subarray(2968,4124))
  this.rank=[unpackRank(bytes.subarray(4124,4267),153),unpackRank(bytes.subarray(4267,4408),153)]
  this.headWeights=unpackRank(bytes.subarray(4408,4761),360)
  this.config=bytes.subarray(4761,4791)
  const v=this.config
  if(v[0]<25||v[1]<110||!v[2]||v[2]>100||!v[3]||v[3]>120||
     v[8]<25||v[9]<25||v[10]>=v[11]||v[11]>100||!v[12]||!v[13]||!v[14]||v[14]>64||v[15]<135||v[17]<135)
   throw Error('Invalid scale settings')
  if(!v[20]||!v[23]||v[19]>100)throw Error('Invalid distance settings')
  if(v[25]>64||!v[26]||!v[27]||v[27]>8)throw Error('Invalid group settings')
  this.fine=new DataView(bytes.buffer,bytes.byteOffset+4791,54)
  const scale=this.fine.getFloat32(46,true)
  if(!Number.isFinite(scale)||scale<=0||!Number.isFinite(this.fine.getFloat32(50,true)))
   throw Error('Invalid fine classifier scale')
  const peaks=this.peaks=bytes.subarray(4845,4849)
  if(!peaks[0]||peaks[1]<v[14]||peaks[1]>64||!peaks[2]||peaks[2]>100||peaks[3]>100)
   throw Error('Invalid peak settings')
  const classifier=unpackRank(bytes.subarray(4849,4973),135,8)
  this.verifier=new DataView(classifier.buffer,classifier.byteOffset,143)
  const guard=this.guard=input.subarray(-110,-103)
  const margin=input[input.length-103]
  if(!margin||margin>40)throw Error('Invalid empty-scene margin')
  this.emptyMargin=margin/100
  const peer=this.peerWeights=input.subarray(-102)
  const pd=new DataView(peer.buffer,peer.byteOffset,102)
  const step=pd.getFloat32(84,true)
  if(!(step>0)||!Number.isFinite(step)||!Number.isFinite(pd.getFloat32(88,true))||
     peer[92]<24||peer[93]>100||!peer[94]||!peer[95]||peer[95]>=100||
     !peer[96]||peer[96]>=100||peer[97]>100||!peer[98]||!peer[99]||!peer[100]||!peer[101])
   throw Error('Invalid peer settings')
  if(!guard[0]||guard[0]>100||!guard[1]||guard[1]>=100||guard[2]>100||guard[3]<70||guard[4]<24||!guard[5]||!guard[6]||guard[6]>=100)
   throw Error('Invalid verification settings')
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,threshold=.7,minHeight=64,time=null,fast=false,crowds=true,extended=!fast,verify=true}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  let a=[]
  if(people){
   if(fast&&!extended&&minHeight===64)a=smallVideo(this,p,w,h,threshold,crowds)
   else if(!fast&&extended&&minHeight<=64&&minHeight<=h&&w*h<=this.config[3]*10000){
    const empty=[],detail=[]
    const boxes=this.person.detect(p,w,h,-Infinity,minHeight,false,this.coverage,(b,z)=>{
     if(z>=-this.emptyMargin)empty.push({...b,score:.7+(z+this.emptyMargin)})
    },verify?(b,z)=>detail.push({...b,score:z}):null)
    a=scaleAdditions(this,p,w,h,boxes,verify,empty,detail).filter(b=>b.score>=threshold)
   }else a=this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null)
  }
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
