// One cache per backend, for the currently displayed photo or paused frame.
// Do not retain pixels or send tracked objects back into this cache.
function frameDetector(model,photo,parallel){
 let lastFrame,cache
 return function(frame,opts,revision,floor){
  const {data,width:w,height:h}=frame
  if(opts.fast){
   cache=null
   return {boxes:model.run(data,w,h,{...opts,time:null}),reused:false}
  }
  if(!cache||lastFrame!==revision){
   cache=new Map()
   lastFrame=revision
  }
  // Fast playback bypasses this cache. Keep each photo mode separate.
  // Consensus scores rank accepted detections. In particular, recovered B
  // detections can have negative scores. Never threshold them a second time.
  const mixed=!photo&&opts.mix&&opts.extended&&opts.verify===true&&opts.threshold===.7
  const key=mixed?'mix':!opts.extended?'basic':opts.verify===false?'extended':opts.verify==='support'?'support':'verified'
  const limit=mixed ? .7 : Math.min(floor,opts.threshold)
  // The tracker and renderer may change their copies of the boxes.
  const select=boxes=>(mixed?boxes:boxes.filter(b=>b.score>=opts.threshold)).map(b=>({...b}))
  const saved=cache.get(key)
  if(saved&&saved.limit<=limit)return {boxes:select(saved.boxes),reused:true}
  const current=cache,settings={...opts,mix:!!mixed,time:null,threshold:limit}
  function save(boxes){
   current.set(key,{boxes,limit})
   return {boxes:select(boxes),reused:false}
  }
  // Only opt-in worker backends can return a promise for a fresh scan.
  if(photo)return photo(data,w,h,settings).then(save)
  if(mixed&&parallel&&w*h>=128000)return parallel(data,w,h).then(save)
  return save(model.run(data,w,h,settings))
 }
}
