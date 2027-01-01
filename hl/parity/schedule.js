// One split selected by learn.cjs. 32-bit wraparound generates the same
// 128 sample locations during training and deployment. No detector gate
// depends on the estimate, only which view to attempt first.
function photoOrder(p,w,h){
 let sum=0
 if(w<2||h<2)return [1,4,2,3]
 for(let i=1;i<=128;i++){
  const u=Math.imul(i,0x9e3779b1)>>>0
  const j=4*((u>>>16)%(h-1)*w+(u&65535)%(w-1))
  sum+=p[j]+2*p[j+1]+p[j+2]
 }
 return (sum>>>7)<=LUMA_CUT?LEFT_ORDER:RIGHT_ORDER
}

// Only the optional third head changes. Never mix backends, scene
// buffers or independently trained pyramids. Reuse the A/B streams.
function completePyramid(model,p,w,h,prior,fine){
 const extra=[],cfg=model.config,net=model.person.net
 if(fine){
  const levels=photoLevels(cfg,w,h,true)
  function* few(){for(const l of levels){if(!l.extra)return;yield l}}
  for(const [{s,size},[z]] of scanLevels(few(),{p,w,h},net))
   extra.push(...hypotheses(z,size[0],s,0,0,cfg[17]/100))
 }
 return [prior[0],prior[1],extra]
}
