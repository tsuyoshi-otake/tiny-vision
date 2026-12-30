;(()=>{
const $=id=>document.getElementById(id),unpack=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
const engine=new TinyVision(unpack(bundle.model)),regular=engine.person,regMask=engine.mask,base=new V1.BodyDetector(unpack(bundle.before).subarray(0,2132),new V1.HumanMask(unpack(bundle.before).subarray(2132))),baseMask=new V1.HumanMask(unpack(bundle.before).subarray(2132))
const canvas=$('photo'),ctx=canvas.getContext('2d',{willReadFrequently:true}),over=$('marked'),pen=over.getContext('2d')
const fg='#bdff69',blue='#56dfff',gold='#ffd05c'
let mode='after',sample=null,video=null,live=null,gen=0,clock=null,playing=false,raf=0,url=null,frame=null,info='',last=[],faceMode=false
// Decode video on the display surface at the source resolution. Keep at
// most one frame in the detector, so a slow device never accumulates a queue.
let worker=null,busy=false,workerFailed=false,epoch=0
function cancelInference(){
 epoch++
 if(worker){worker.terminate();worker=null}
 busy=false
}
function processFrame(data,opts){
 if(!worker){
  const logic=`
   const tv=new TinyVision(new Uint8Array(${JSON.stringify([...unpack(bundle.model)])}))
   const prev=new Uint8Array(${JSON.stringify([...unpack(bundle.before)])})
   const mask=new V1.HumanMask(prev.subarray(2132))
   const prior=new V1.BodyDetector(prev.subarray(0,2132),mask)
   const current=tv.person,currentMask=tv.mask
   self.onmessage=({data:{frame,opts,old}})=>{
    tv.person=old?prior:current;tv.mask=old?mask:currentMask
    const t=performance.now()
    const boxes=tv.run(frame.data,frame.width,frame.height,opts)
    self.postMessage({boxes,ms:performance.now()-t})
   }`
  const path=URL.createObjectURL(new Blob([$('engineCode').textContent,'\n',logic],{type:'text/javascript'}))
  try{worker=new Worker(path)}finally{URL.revokeObjectURL(path)}
  const id=epoch
  worker.onmessage=({data})=>{
   if(id!==epoch)return
   busy=false
   if(!playing||video?.seeking)return
   last=data.boxes;render(last)
   $('speed').textContent=Math.round(data.ms)+' ms / frame'
  }
  worker.onerror=()=>{if(id===epoch){cancelInference();workerFailed=true}}
 }
 busy=true
 worker.postMessage({frame:data,opts,old:mode==='before'})
}
function press(id,f){$(id).setAttribute('aria-pressed',String(f))}
function error(t=''){$('error').textContent=t}
function controls(){
 const gt=mode==='teacher',cached=mode==='overlay'
 for(let n of ['before','after','overlay','teacher'])press(n,n===mode)
 $('teacher').disabled=!sample?.gt
 $('teacher').hidden=!bundle.scenes.some(r=>r.gt)
 $('teacherHelp').hidden=$('teacher').hidden
 $('skip').hidden=$('restart').hidden=!video||!sample?.video
 $('overlay').hidden=!bundle.gallery
 $('overlay').disabled=!bundle.gallery?.[sample?.key]
 $('overlayHelp').hidden=!bundle.gallery
 $('which').classList.toggle('four',!!bundle.gallery&&!bundle.pages)
 $('hint').textContent=cached?'YOLO11n-segのスコア下限は0.25です。':'誤検出が多い場面ではしきい値を上げてください。'
 for(let k of ['person','mask','car','trail','threshold','restore','strict'])$(k).disabled=gt||(cached&&k!=='mask')||(k==='trail'&&!video)||(['mask','threshold','restore','strict'].includes(k)&&!$('person').checked)
 $('explanation').textContent=cached?'YOLO11n-segで事前計算した人物の枠とマスクです。サンプル写真で比較できます。':gt?'AIが付けた概算の輪郭です。モデルの予測は非表示です。':mode==='before'?'前回の2,904バイト版です。同じ写真で今回の結果と比べられます。':'人物の候補を見つけた後に、周囲の色や輪郭を調べて誤検出を減らします。'
 $('num').textContent=cached?'0.25':(+$('threshold').value).toFixed(2)
 $('pause').textContent=playing?'一時停止':'再生'
 $('caption').textContent=info
 $('player').hidden=!video
 $('seek').hidden=!!live
 $('cam').textContent=live?'カメラ停止':'カメラ'
 Array.from($('gallery').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(sample===bundle.scenes[i])))
}
function badge(x,y,col,str){
 pen.font='bold 12px monospace'
 const w=pen.measureText(str).width+8
 x=Math.min(Math.max(x,0),canvas.width-w);y=Math.max(0,y-16)
 pen.fillStyle=col;pen.fillRect(x,y,w,16);pen.fillStyle='#101c1d';pen.fillText(str,x+4,y+12)
}
const maskCanvas=document.createElement('canvas');maskCanvas.width=32;maskCanvas.height=64
const maskctx=maskCanvas.getContext('2d'),cells=maskctx.createImageData(32,64)
function drawCachedMask(cache){
 const {width:w,height:h}=cache
 if(canvas.width!==w||canvas.height!==h)throw Error('Image size changed')
 const bitmap=pen.createImageData(w,h)
 let start=0,len=0,shift=0,fgRun=false,pixels=0
 for(const byte of unpack(cache.mask)){
   len|=(byte&127)<<shift
   if(byte&128){shift+=7;continue}
   if(fgRun){
     pixels+=len
     for(let j=start;j<start+len;j++){
       const i=j*4
       bitmap.data[i]=177;bitmap.data[i+1]=255;bitmap.data[i+2]=86;bitmap.data[i+3]=86
     }
   }
   start+=len;len=0;shift=0;fgRun=!fgRun
 }
 if(start!==w*h||pixels!==cache.pixels)throw Error('Damaged comparison mask')
 pen.putImageData(bitmap,0,0)
}
function render(res,gt=false,cache=null){
 pen.clearRect(0,0,canvas.width,canvas.height)
 if(gt){
   res.forEach((d,i)=>{
    pen.beginPath();for(let [x,y] of d.poly)pen.lineTo(x,y);pen.closePath()
    pen.fillStyle='rgba(254,196,51,.28)';pen.strokeStyle=gold;pen.lineWidth=1.35;pen.fill();pen.stroke()
    badge(d.x,d.y,gold,'T'+(i+1))
   })
 }else{
  if(cache&&$('mask').checked)drawCachedMask(cache)
  for(let d of res)if(d.mask){
    for(let j=0;j<2048;j++){const p=4*j;cells.data[p]=177;cells.data[p+1]=255;cells.data[p+2]=86;cells.data[p+3]=d.mask[j]?86:0}
    maskctx.putImageData(cells,0,0)
    pen.drawImage(maskCanvas,d.x,d.y,d.w,d.h)
  }
  for(let [i,d] of res.entries()){
   const color=d.label==='car'?blue:fg
   pen.strokeStyle=color;pen.lineWidth=1.35
   pen.strokeRect(d.x,d.y,d.w,d.h)
   if($('trail').checked&&d.trail?.length>1){
    pen.beginPath();for(let [a,b] of d.trail)pen.lineTo(a,b);pen.lineWidth=2.5;pen.stroke()
   }
   badge(d.x,d.y,color,(d.label==='car'?'C':'P')+String(d.id||i+1).padStart(2,'0'))
  }
 }
 $('hits').textContent=''
 if(sample?.gt&&!gt&&(cache||$('person').checked)){
   const used=new Set()
   for(const d of res)if(d.label==='person'){
    let found=-1,high=.5
    sample.gt.forEach((b,i)=>{const j=iou(b,d);if(!used.has(i)&&j>=high){high=j;found=i}})
    if(found!==-1)used.add(found)
   }
   $('hits').textContent='参照枠と一致　'+used.size+' / '+sample.gt.length
 }
 $('people').textContent=gt?res.length:(cache||$('person').checked)?res.filter(d=>d.label==='person').length:'–'
 $('cars').textContent=!gt&&!cache&&$('car').checked?res.filter(d=>d.label==='car').length:'–'
}
function predict(asyncFrame=false){
 controls()
 if(!frame)return
 if(mode==='overlay'&&sample&&bundle.gallery?.[sample.key]){
   const cache=bundle.gallery[sample.key]
   render(cache.boxes.map(([x,y,w,h,score])=>({x,y,w,h,score,label:'person'})),false,cache)
   $('speed').textContent='事前計算'
   return
 }
 if(mode==='teacher'&&sample){render(sample.gt,true);$('speed').textContent='参照輪郭';return}
 const t=performance.now()
 engine.person=mode==='before'?base:regular
 engine.mask=mode==='before'?baseMask:regMask
 const time=video?(live?t/1000:video.currentTime):null
 const opts={people:$('person').checked,cars:$('car').checked,masks:$('mask').checked,threshold:+$('threshold').value,time}
 if(asyncFrame&&playing&&video&&!workerFailed){
  try{processFrame(frame,opts);return}catch{cancelInference();workerFailed=true}
 }
 cancelInference()
 last=engine.run(frame.data,frame.width,frame.height,opts)
 $('speed').textContent=Math.round(performance.now()-t)+' ms / frame'
 render(last)
}
function take(obj,asyncFrame=false){
 let w=obj.videoWidth||obj.width,h=obj.videoHeight||obj.height
 if(!w||!h)return
 $('size').textContent=w+' × '+h
 const k=Math.min(1,(video?640:1080)/Math.max(w,h))
 w=Math.max(1,Math.round(w*k));h=Math.max(1,Math.round(h*k))
 if(canvas.width!==w||canvas.height!==h||over.width!==w){
  canvas.width=over.width=w;canvas.height=over.height=h
 }
 if(obj===video&&video.videoWidth){
  canvas.hidden=true;video.hidden=false
  const poster=$('preview')
  // The first decoded video surface may still be black on loadeddata.
  if(poster&&video.currentTime<=.02)obj=poster
  else poster?.remove()
 }
 ctx.drawImage(obj,0,0,w,h);frame=ctx.getImageData(0,0,w,h)
 if(video){
  if(!live)$('seek').value=video.duration?1000*video.currentTime/video.duration:0
  $('seconds').textContent=live?'LIVE':video.currentTime.toFixed(1)+(Number.isFinite(video.duration)?' / '+Math.round(video.duration):'')+' s'
 }
 predict(asyncFrame)
}
function stop(){
 $('preview')?.remove()
 sourceAbort?.abort();sourceAbort=null
 cancelInference()
 gen++;playing=false;cancelAnimationFrame(raf);clock=null
 if(live)live.getTracks().forEach(t=>t.stop())
 if(video){video.pause();video.srcObject=null;video.replaceChildren();video.removeAttribute('src');video.load();video.remove();canvas.hidden=false}
 if(url)URL.revokeObjectURL(url)
 url=null;live=null;video=null;engine.reset();error();controls()
}
function tick(){
 if(!video||!playing)return
 if(!busy&&video.readyState>=2&&!video.seeking&&(clock===null||clock>video.currentTime||video.currentTime-clock>=1/16)){
  clock=video.currentTime;take(video,true)
 }
 raf=requestAnimationFrame(tick)
}
function select(m){
 mode=m;engine.reset();predict()
}
function switchTab(cls){
 if(faceMode===cls&&$('research').hidden)return
 $('research').hidden=true;press('learn',false)
 stop();faceMode=cls;press('portrait',cls);press('street',!cls)
 $('screen').hidden=cls;$('classify').hidden=!cls
 document.querySelector('.actions').hidden=cls
 if(!cls&&sample?.video){openMedia(sample,true,false,true);return}
 if(!cls&&!sample&&frame){info='停止中';select('after')}
}
function credit(row){
 const c=$('credit');c.hidden=!row?.author
 if(c.hidden)return
 function link(title,href){
   const a=document.createElement('a');a.href=href;a.textContent=title
   a.target='_blank';a.rel='noopener noreferrer';return a
 }
 const url='https://commons.wikimedia.org/wiki/File:'+encodeURIComponent(row.title.replaceAll(' ','_'))
 const license=row.license.replace('/',' ').toUpperCase()
 c.replaceChildren(link(row.video?'原動画':'原写真',url),'　'+row.author+'　',link('CC '+license,'https://creativecommons.org/licenses/'+row.license+'/'),row.video?'　抜粋・切り出し・無音':'　縮小・WebP変換')
 if(row.original)c.append('　',link('撮影者の動画',row.original))
}
// Play the local HLS playlist directly where supported. On MSE browsers,
// fetch the current fragment first, then buffer a short distance ahead.
let sourceAbort=null
async function loadSample(v,current){
 const root='samples/shibuya/',type='video/mp4; codecs="avc1.640028"'
 const ac=sourceAbort=new AbortController()
 async function read(path){
  const res=await fetch(root+path,{signal:ac.signal})
  if(!res.ok)throw Error('Video segment '+res.status)
  return res.arrayBuffer()
 }
 const parts=Array.from({length:11},(_,i)=>'view'+String(i).padStart(2,'0')+'.m4s')
 if(v.canPlayType('application/vnd.apple.mpegurl')){
  v.src=root+'index.m3u8'
 }else if(window.MediaSource?.isTypeSupported(type)){
  const ms=new MediaSource()
  ms.addEventListener('sourceopen',async()=>{
   if(gen!==current||ms.sourceBuffers.length)return
   try{
    const buf=ms.addSourceBuffer(type)
    ms.duration=66
    let fetching=false,init=false
    const have=i=>{
     for(let k=0;k<buf.buffered.length;k++){
      if(buf.buffered.start(k)<=6*i+.5&&buf.buffered.end(k)>6*i+5.5)return true
     }
     return false
    }
    async function pump(){
     if(current!==gen||fetching||buf.updating||ms.readyState!=='open')return
     const start=Math.min(10,Math.floor(v.currentTime/6))
     let i=start
     while(i<parts.length&&have(i))i++
     if(init&&(i===parts.length||i>start+2)){
      if(parts.every((_,j)=>have(j)))ms.endOfStream()
      return
     }
     fetching=true
     try{
      const bytes=await read(init?parts[i]:'init.mp4')
      if(current!==gen)return
      buf.appendBuffer(bytes);init=true
     }catch(e){
      if(gen===current){v.pause();playing=false;controls();error('動画の読み込みに失敗しました。横断歩道を選び直してください。')}
     }finally{fetching=false}
    }
    buf.addEventListener('updateend',pump)
    v.addEventListener('seeking',pump);v.addEventListener('timeupdate',pump)
    pump()
   }catch(e){if(current===gen)error('このブラウザーでは動画を読み込めません。')}
  },{once:true})
  v.src=url=URL.createObjectURL(ms)
 }else{
  const h264=v.canPlayType(type)
  const files=h264?['init.mp4',...parts]:Array.from({length:5},(_,i)=>'alt-0'+i)
  const buffers=await Promise.all(files.map(read))
  if(current!==gen)return
  v.src=url=URL.createObjectURL(new Blob(buffers,{type:h264?'video/mp4':'video/webm'}))
 }
}
async function openMedia(input,isSample=false,camera=false,initial=false){
 switchTab(false);stop()
 const current=gen
 sample=isSample?input:null
 if((mode==='teacher'&&!sample?.gt)||(mode==='overlay'&&!bundle.gallery?.[sample?.key]))mode='after'
 credit(sample)
 frame=null;render([])
 $('splash').hidden=!isSample
 if(isSample)$('splash').textContent='読み込み中…'
 info=isSample?'渋谷　/　'+input.name+'　'+(bundle.pages?(input.video?'動画':'写真'):(input.train?'学習用':'評価用')):camera?'カメラ':input.name.slice(0,32)
 try{
  if(camera||sample?.video||(!isSample&&input.type.startsWith('video/'))){
   if(camera){
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:960},audio:false})
    if(gen!==current){stream.getTracks().forEach(t=>t.stop());return}
    live=stream
   }
   const v=video=document.createElement('video');v.muted=true;v.playsInline=true
   v.hidden=true;v.disablePictureInPicture=true;canvas.after(v)
   v.onended=()=>{if(gen===current){playing=false;cancelInference();take(v);controls()}}
   v.onseeking=()=>{if(gen===current){cancelInference();pen.clearRect(0,0,over.width,over.height)}}
   v.onseeked=()=>{if(current===gen){engine.reset();clock=v.currentTime;take(v)}}
   if(camera)v.srcObject=live
   else if(sample?.video){
    v.loop=true
    v.onerror=()=>{if(current===gen){playing=false;controls();error('動画を再生できません。下の写真もお試しください。')}}
    // Start with a real prediction on the poster, also when autoplay is restricted.
    const poster=new Image();poster.src=input.img
    await poster.decode()
    if(gen!==current)return
    poster.id='preview';poster.alt='渋谷スクランブル交差点'
    v.after(poster);v.poster=input.img
    $('splash').hidden=true;take(poster)
    v.preload='auto'
    v.addEventListener('loadeddata',()=>{
      if(current===gen&&!playing)take(v)
    },{once:true})
    await loadSample(v,current)
    if(gen!==current)return
    if(initial&&matchMedia('(prefers-reduced-motion: reduce)').matches)return
   }else v.src=url=URL.createObjectURL(input)
   try{await v.play()}catch(e){
     if(gen!==current)return
     if(e.name==='NotAllowedError'&&sample?.video){controls();return}
     throw e
   }
   if(gen!==current)return
   $('splash').hidden=true;playing=true;controls();tick()
  }else{
   const blob=isSample?(bundle.pages?await (await fetch(input.img)).blob():new Blob([unpack(input.img.split(',')[1])],{type:'image/webp'})):input
   const image=await createImageBitmap(blob)
   if(current===gen){$('splash').hidden=true;take(image)}
   image.close()
  }
 }catch(e){if(current===gen){stop();$('splash').hidden=true;info='読み込みエラー';frame=null;ctx.clearRect(0,0,canvas.width,canvas.height);render([]);controls();error(camera?'カメラの許可とブラウザの対応状況をご確認ください。':'画像か動画を読み込めませんでした。JPEG、PNG、WebP、MP4、WebMをお試しください。')}}
}
$('restart').onclick=()=>{if(video&&sample?.video)video.currentTime=0}
$('skip').onclick=()=>{if(video&&sample?.video)video.currentTime=32.05}
$('pause').onclick=async()=>{
 if(!video)return
 if(playing){
  video.pause();playing=false;cancelAnimationFrame(raf);cancelInference()
  if(video.readyState>=2&&!video.seeking)take(video)
 }
 else{
  const v=video,id=gen
  if(v.ended){v.currentTime=0;engine.reset()}
  try{await v.play()}catch(e){if(id===gen&&e.name!=='AbortError')error('再生できませんでした。');return}
  if(id!==gen||v.paused||playing)return
  playing=true;tick()
 }
 controls()
}
$('seek').oninput=()=>{if(video&&Number.isFinite(video.duration))video.currentTime=+$('seek').value*video.duration/1000}
$('cam').onclick=()=>{if(live){stop();info='カメラ停止中';controls()}else openMedia(null,false,true)}
for(let n of ['before','after','overlay','teacher'])$(n).onclick=()=>select(n)
for(let n of ['person','car','mask','threshold','trail'])$(n).oninput=()=>{if(n==='person'||n==='car')engine.reset();predict()}
$('restore').onclick=()=>{$('threshold').value=.7;predict()}
$('strict').onclick=()=>{$('threshold').value=1.2;predict()}
$('learn').onclick=()=>{
 stop();press('portrait',false);press('street',false);press('learn',true)
 $('screen').hidden=true;$('classify').hidden=true;$('research').hidden=false
 document.querySelector('.actions').hidden=true
}
$('street').onclick=()=>switchTab(false);$('portrait').onclick=()=>switchTab(true)
async function faceFile(f){
 error()
 try{
  const bitmap=await createImageBitmap(f),s=Math.min(bitmap.width,bitmap.height)
  const context=$('face').getContext('2d',{willReadFrequently:true})
  context.drawImage(bitmap,(bitmap.width-s)/2,(bitmap.height-s)/2,s,s,0,0,256,256);bitmap.close()
  $('fhelp').hidden=true;$('face').hidden=false
  const score=engine.portrait.predict(context.getImageData(0,0,256,256).data,256,256)
  $('guess').textContent='予測ラベル　'+(score>0?'女性':'男性')
 }catch(e){$('face').hidden=true;$('fhelp').hidden=false;$('guess').textContent='未入力';error('顔画像のファイルを確認してください。')}
}
for(let [id,pick,fn] of [['load','pick',openMedia],['faceopen','facepick',faceFile]]){
 $(id).onclick=()=>$(pick).click();$(pick).onchange=()=>{const f=$(pick).files[0];if(f)fn(f);$(pick).value=''}
}
for(let n of ['dragover','dragleave','drop'])window.addEventListener(n,e=>{
 e.preventDefault();if(!$('research').hidden)return;$(faceMode?'fdrop':'stage').classList.toggle('over',n==='dragover')
 if(n==='drop'&&e.dataTransfer.files.length)(faceMode?faceFile:openMedia)(e.dataTransfer.files[0])
})
window.addEventListener('pagehide',stop)
window.addEventListener('pageshow',e=>{if(e.persisted&&sample?.video&&!$('screen').hidden)openMedia(sample,true,false,true)})
$('bytes').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([unpack(bundle.model)],{type:'application/octet-stream'}));a.download='vision-3k-v8.bin';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500)
}
$('bytes').title='学習済みパラメーターを保存'
function enlarge(on){
 $('media').classList.toggle('wide',on)
 document.body.classList.toggle('expanded',on)
 $('expand').textContent=on?'戻す':'拡大'
 $('expand').setAttribute('aria-label',on?'通常表示に戻す':'映像を拡大')
 press('expand',on)
}
$('expand').onclick=()=>enlarge(!$('media').classList.contains('wide'))
window.addEventListener('keydown',e=>{if(e.key==='Escape')enlarge(false)})
if(bundle.pages){
 bundle.scenes[0].img+='?street=2'
 $('selection').classList.add('examples-public')
 $('selection').querySelector('h2').textContent='渋谷スクランブル交差点'
 $('selection').querySelector('span').textContent='動画と写真を切り替える'
 $('teacherHelp').hidden=true
}
for(let row of bundle.scenes){
 const n=document.createElement('button')
 if(bundle.pages){
   const img=document.createElement('img'),label=document.createElement('div'),chip=document.createElement('small')
   img.alt='';img.src=row.img
   label.textContent=row.name;chip.textContent=row.video?'▶ 1:06':'写真'
   label.append(chip);n.append(img,label)
 }else n.innerHTML='<img alt="" src="'+row.img+'"><div>'+row.name+' <small class="'+(row.train?'':'held')+'">'+(row.train?'学習':'評価')+'</small></div>'
 n.onclick=()=>openMedia(row,true);$('gallery').append(n)
}
if(bundle.scenes.length)openMedia(bundle.scenes[bundle.pages?0:7],true,false,true)
else{$('selection').hidden=true;$('splash').hidden=false;controls()}
const [v7,v8]=bundle.metrics.check8
const [prev,now,strict]=bundle.bg
$('background').textContent='人物の注釈がない150枚で、1人以上を検出した写真は前回の'+prev.positive+'枚から今回の'+now.positive+'枚になりました。抑制設定では'+strict.positive+'枚です。未注釈の人物が写る可能性もあるため、参考値です。'
const pct=x=>(x*100).toFixed(2)+'%'
$('findings').innerHTML=[['人物検出 F1','F1'],['正しく検出した枠','tp'],['誤検出','fp']].map(([title,k])=>'<div>'+title+'<strong>'+[v7,v8].map(x=>k==='F1'?pct(x[k]):x[k]).join(' → ')+'</strong></div>').join('')
$('lead').textContent='学習や調整に使っていない300枚に、評価対象の人物が'+v8.n+'人写っています。見逃しは'+v7.fn+'人から'+v8.fn+'人になりました。'+(v8.F1<.8?'目標の80%まであと'+(80-100*v8.F1).toFixed(2)+'ポイントです。':'目標の80%に到達しました。')
for(let [name,title] of [['check8','COCO　独立評価300枚・'+v8.n+'例'],['val8','COCO val2017　200枚・344例'],['penn','Penn-Fudan　33枚・85例'],['shibuya','渋谷　2枚・概算18例']]){
 const m=bundle.metrics[name]
 const rows=[['一致した人物枠',d=>d.tp+' / '+d.n],['誤検出',d=>d.fp+' 件'],['適合率',d=>(d.precision*100).toFixed(2)+'%'],['再現率',d=>(d.recall*100).toFixed(2)+'%'],['検出F1',d=>(d.F1*100).toFixed(2)+'%'],['マスクIoU・全画面',d=>(d.IoU*100).toFixed(2)+'%'],['マスクIoU・正解枠内',d=>(d.oracle*100).toFixed(2)+'%']]
 $('metrics').insertAdjacentHTML('beforeend','<h3>'+title+'</h3><table><thead><tr><th>指標</th><th>前回 v7</th><th>今回 v8</th></tr></thead><tbody>'+rows.map(([label,get])=>'<tr><td>'+label+'</td>'+m.map(item=>'<td>'+get(item)+'</td>').join('')+'</tr>').join('')+'</tbody></table>')
}


const models=[bundle.metrics.val8[1],bundle.other]
$('yolo').innerHTML=[['正検出',d=>d.tp+'人'],['見逃し',d=>d.fn+'人'],['誤検出',d=>d.fp+'件'],['適合率',d=>pct(d.precision)],['再現率',d=>pct(d.recall)],['検出F1',d=>pct(d.F1)],['マスクIoU',d=>pct(d.IoU)],['CPU中央値',(_,i)=>bundle.timing[i].toFixed(1)+' ms'],['重み・定数',(_,i)=>i?'11,600,904 B':'3,026 B']].map(([t,fmt])=>'<tr><td>'+t+'</td>'+models.map((d,i)=>'<td>'+fmt(d,i)+'</td>').join('')+'</tr>').join('')
$('compare').innerHTML=[['適合率','precision'],['再現率','recall'],['検出F1','F1'],['全画面のマスクIoU','IoU']].map(([t,k])=>'<tr><td>'+t+'</td><td>'+pct(v8[k])+'</td><td>'+pct(bundle.strict[k])+'</td></tr>').join('')
})()
