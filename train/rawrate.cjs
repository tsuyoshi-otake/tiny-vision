const fs=require('fs'),d=process.env.T6
for(let k of ['dev4','dev','dev5','bgdev6']){
 const pref=d+'/'+k+'-0',buf=fs.readFileSync(pref+'.raw')
 const rows=fs.readFileSync(pref+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
 const z=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4)
 for(let [i,r]of rows.entries())r.z=Array.from({length:r.count},(_,j)=>Array.from(z.subarray((i*350+j)*18,(i*350+j)*18+6)))
 fs.writeFileSync(d+'/approx'+k+'.json',JSON.stringify(rows))
}
