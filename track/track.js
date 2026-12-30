class Tracker {
  constructor(){ this.reset() }
  reset(){ this.a=[]; this.next=1; this.time=-Infinity }
  update(detections,time){
    if(time<this.time)this.reset()
    this.time=time
    const a=this.a=this.a.filter(t=>time-t.time<=1)
    const points=detections.map(d=>[d.x+d.w/2,d.y+d.h/2])
    const costs=detections.map(({w,h,label},i)=>a.map(t=>{
      if(t.label!==label)return 1
      const dt=time-t.time, W=w+t.w||1, H=h+t.h||1
      const x=(points[i][0]-t.x-t.vx*dt)/W
      const y=(points[i][1]-t.y-t.vy*dt)/H
      const scale=((w-t.w)/W)**2+((h-t.h)/H)**2
      return Math.min(1,(6*x*x+10*y*y)/(1+dt*3)+3*scale+dt*.16)
    }))
    // Minimum-cost assignment. Each row can also take a dummy column at cost 1.
    const n=detections.length, m=a.length+n, zero=()=>Array(m+1).fill(0)
    const u=zero(),v=zero(),row=zero(),prev=zero(),match=[]
    for(let i=1;i<=n;i++){
      row[0]=i
      const used=zero(),best=zero().fill(Infinity)
      let j=0
      do{
        used[j]=1
        const r=row[j],c=costs[r-1]
        let delta=Infinity,k=0
        for(let l=1;l<=m;l++)if(!used[l]){
          const d=(c[l-1]??1)-u[r]-v[l]
          if(d<best[l]){best[l]=d;prev[l]=j}
          if(best[l]<delta){k=l;delta=best[l]}
        }
        for(let l=0;l<=m;l++){
          if(used[l]){u[row[l]]+=delta;v[l]-=delta}
          else best[l]-=delta
        }
        j=k
      }while(row[j])
      do{row[j]=row[prev[j]];j=prev[j]}while(j)
    }
    a.forEach((t,j)=>{
      const i=row[j+1]-1
      if(i>=0&&costs[i][j]<1)match[i]=t
    })
    return detections.map((d,i)=>{
      const [x,y]=points[i],t=match[i]||{id:this.next++,vx:0,vy:0,trail:[]}
      if(!match[i])a.push(t)
      const dt=time-t.time
      if(dt>0){
        const k=t.trail.length<2?1:.65
        t.vx+=k*((x-t.x)/dt-t.vx)
        t.vy+=k*((y-t.y)/dt-t.vy)
      }
      t.trail=t.trail.slice(dt===0?-20:-19,dt===0?-1:undefined).concat([[x,y]])
      Object.assign(t,{x,y,w:d.w,h:d.h,label:d.label,time})
      return {...d,id:t.id,trail:t.trail}
    })
  }
}
