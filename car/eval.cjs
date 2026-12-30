const fs=require('node:fs')
const {CarDetector,read}=require('./data.cjs')
const model=new CarDetector(fs.readFileSync(__dirname+'/car.bin'))
const root=process.argv[2]
function iou(t,d){
  const w=Math.max(0,Math.min(d.x+d.w,t.x+t.w)-Math.max(d.x,t.x))
  const h=Math.max(0,Math.min(d.y+d.h,t.y+t.h)-Math.max(d.y,t.y))
  return w*h/(d.w*d.h+t.w*t.h-w*h)
}
let allTP=0,allN=0,allP=0
function report(tp,p,n){
  console.log({tp,fp:p-tp,fn:n-tp,precision:+(tp/p).toFixed(4),recall:+(tp/n).toFixed(4),F1:+(2*tp/(n+p)).toFixed(4)})
}
for(const suffix of ['','_Scale']){
  const lines=fs.readFileSync(root+'/trueLocations'+suffix+'.txt','utf8').trim().split(/\r?\n/)
  const summary=[]
  let num=0
  for(const line of lines){
    const id=Number(line.split(':')[0])
    const gt=Array.from(line.matchAll(/\((-?\d+),(-?\d+)(?:,(\d+))?\)/g),m=>({x:+m[2],y:+m[1],w:+m[3]||100,h:.4*(+m[3]||100)}))
    num+=gt.length
    const [pixels,w,h]=read('TestImages'+suffix+'/test-'+id)
    const rgba=new Uint8ClampedArray(4*w*h)
    pixels.forEach((z,i)=>{rgba.fill(z,4*i,4*i+3);rgba[4*i+3]=255})
    for(const det of model.detect(rgba,w,h)){
      const ranked=gt.map(t=>iou(t,det))
      const top=Math.max(0,...ranked),hit=top>=.5
      if(hit)gt.splice(ranked.indexOf(top),1)
      summary.push({hit,score:det.score})
    }
  }
  console.log('TestImages'+suffix,lines.length,'images',num,'cars')
  if(lines.length!==(suffix?108:170)||num!==(suffix?139:200))throw Error("Unexpected dataset")
  const tp=summary.filter(d=>d.hit).length
  report(tp,summary.length,num)
  allTP+=tp;allP+=summary.length;allN+=num
}
console.log('Combined at IoU >= 0.50')
report(allTP,allP,allN)
