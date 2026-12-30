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
  const key=opts.extended,limit=Math.min(floor,opts.threshold)
  let saved=cache.get(key)
  const reused=!!saved&&saved.limit<=limit
  if(!reused){
   const boxes=model.run(data,w,h,{...opts,time:null,masks:false,threshold:limit})
   saved={boxes,limit,masks:new Map()}
   cache.set(key,saved)
  }
  const boxes=[]
  for(const b of saved.boxes){
   if(b.score<opts.threshold)continue
   const item={...b}
   if(opts.masks){
    if(!saved.masks.has(b))saved.masks.set(b,model.mask.predict(data,w,h,b))
    item.mask=saved.masks.get(b)
   }
   boxes.push(item)
  }
  return {boxes,reused}
 }
}
