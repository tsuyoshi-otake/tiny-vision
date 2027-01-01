// Every scan returns up to 60 records sorted by score with stable
// raster ties. Merge just enough to find the prefix length per level.
// Decode in level order so the downstream stable sort has identical ties.
function rankedView(net,view){
 const levels=Array.from(scanLevels(viewLevels(view),view,net.net))
 const n=levels.length,offset=new Int32Array(n),top=new Float32Array(n)
 for(let i=0;i<n;i++)top[i]=levels[i][1][0][0]??-Infinity
 for(let k=0;k<350;k++){
  let at=-1,value=-Infinity
  for(let i=0;i<n;i++)if(top[i]>value){at=i;value=top[i]}
  if(at<0)break
  const z=levels[at][1][0],j=offset[at]+=RECORD
  top[at]=j<z.length?z[j]:-Infinity
 }
 const raw=[]
 for(let i=0;i<n;i++)if(offset[i]){
  const [{size,s,ox,oy},[z]]=levels[i]
  raw.push(...hypotheses(z.subarray(0,offset[i]),size[0],s,ox,oy))
 }
 return raw
}
