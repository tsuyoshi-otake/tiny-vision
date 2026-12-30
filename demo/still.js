// One cache per worker, for the currently displayed photo or paused frame.
// Do not retain pixels or send tracked objects back into this cache.
function frameDetector(model){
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
  const key=!opts.extended?'basic':opts.verify===false?'extended':opts.verify==='support'?'support':'verified'
  const limit=Math.min(floor,opts.threshold)
  let saved=cache.get(key)
  const reused=!!saved&&saved.limit<=limit
  if(!reused){
   const boxes=model.run(data,w,h,{...opts,time:null,threshold:limit})
   saved={boxes,limit}
   cache.set(key,saved)
  }
  // The tracker and renderer may change their copies of the boxes.
  const boxes=saved.boxes.filter(b=>b.score>=opts.threshold).map(b=>({...b}))
  return {boxes,reused}
 }
}
