;(()=>{
const $=id=>document.getElementById(id),unpack=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
const model=unpack(bundle.model),engine=new TinyVision(model)
$('detectorBytes').textContent=model.length.toLocaleString('en-US')
const canvas=$('photo'),ctx=canvas.getContext('2d',{willReadFrequently:true}),over=$('marked'),pen=over.getContext('2d')
const fg='#bdff69'
// Remember the photo / paused preference while playback uses the fast path.
let revision=0,localDetect=null
const floor=+$('threshold').min
let preferMix=$('mix').checked
let extended=$('extended').checked
let sample=null,video=null,live=null,gen=0,clock=null,playing=false,raf=0,url=null,frame=null,info='',last=[]
// Only one inference may be in flight. A generation change (seek, pause,
// source change or another user request) invalidates stale worker replies.
let worker=null,workerPath=null,busy=false,workerFailed=false,epoch=0,debounce=0,videoCallback=0
// Choose the default once: the SIMD engine, or WebGPU where SIMD is missing.
// Changing media must never override a manual choice.
const gpuAvailable=typeof Worker!=='undefined'&&!!navigator.gpu
$('gpu').checked=gpuAvailable&&!engine.kernels
let gpuFailed=false,gpuEpoch=-1
function useGPU(){
 return gpuAvailable&&$('gpu').checked&&!gpuFailed&&!workerFailed
}
function updateMix(){
 const toggle=$('mix'),hint=$('mixHint')
 const compatible=extended&&$('verify').value==='standard'&&+$('threshold').value===.7
 toggle.disabled=!$('person').checked||playing||useGPU()||!compatible
 toggle.checked=preferMix&&!toggle.disabled
 hint.hidden=playing||!$('person').checked
 const text=useGPU()?'写真の精度を優先するにはWebGPUをオフにしてください。':
  !compatible?'追加検出をオン、枠の再確認を標準、しきい値を0.70にすると使えます。':
  preferMix?'精度優先・CPUで4通りの追加検出を行います。数秒かかる場合があります。':
   '速度優先・従来の方法で検出します。'
 if(hint.textContent!==text)hint.textContent=text
}
function updateGPU(){
 const input=$('gpu'),status=$('gpuStatus')
 if(workerFailed||gpuFailed)input.checked=false
 updateMix()
 input.disabled=!gpuAvailable||workerFailed||!$('person').checked
 const text=!$('person').checked?'検出オフ':
  !gpuAvailable?'未対応・CPUで検出':
  workerFailed||gpuFailed?'利用不可・CPUに切替':
  !input.checked?'CPUで検出':
  !playing&&!frame?'入力時に確認':
  gpuEpoch===epoch?'WebGPU使用中':'準備中…'
 if(status.textContent!==text){
  status.textContent=text
  status.classList.toggle('active',text==='WebGPU使用中')
 }
}
const overlay=new PlaybackOverlay(),probe=document.createElement('canvas'),mini=document.createElement('canvas')
const probeCtx=probe.getContext('2d',{willReadFrequently:true}),miniCtx=mini.getContext('2d',{willReadFrequently:true})
let scanSize=512,average=0,lastStamp=null,clockText=''
let reading=null,plane=null,planar=true
function cancelInference(){
 // An in-flight copy still owns its plane until its promise settles.
 if(reading){reading=null;plane=null}
 clearTimeout(debounce)
 epoch++
 if(worker){
  worker.terminate()
  URL.revokeObjectURL(workerPath)
  workerPath=null
 }
 worker=null;busy=false;localDetect=null
}
function finish({boxes,time,ms,width,height,reused}){
 busy=false
 if(video?.seeking)return
 if(playing){
  // Aim for timely measurements even on slower devices. Track and draw
  // in the original overlay coordinates across changes in inference size.
  average=average ? .75*average+.25*ms : ms
  if(average>260&&scanSize>384){scanSize-=64;average=0}
  else if(average<110&&scanSize<640){scanSize+=64;average=0}
  // Controls may have changed while the worker was running.
  const threshold=+$('threshold').value
  boxes=boxes.filter(b=>b.score>=threshold)
  const sx=canvas.width/width,sy=canvas.height/height
  for(const b of boxes){b.x*=sx;b.y*=sy;b.w*=sx;b.h*=sy}
 }
 last=time===null?boxes:engine.tracker.update(boxes,time)
 if(playing)overlay.observe(last,time,probe.width/canvas.width,probe.height/canvas.height,videoTime())
 else render(last)
 $('speed').textContent=Math.round(ms)+(reused?' ms / 再表示':' ms / 検出')
}
function processFrame(data,opts){
 if(!worker){
  const logic=`
   const tv=new TinyVision(new Uint8Array(${JSON.stringify([...model])}))
   const createDetector=(${frameDetector.toString()})
   // A photo uses at most four workers on modest devices and eight
   // where memory and concurrency allow. Video never enters this pool.
   const canFork=tv.mix&&tv.kernels&&typeof Worker==='function'&&
    navigator.hardwareConcurrency>=4&&(!navigator.deviceMemory||navigator.deviceMemory>=4)
   const threads=canFork?Math.min(navigator.hardwareConcurrency,navigator.deviceMemory>=8?8:4):1
   // A file:// document and its worker have different opaque origins.
   // Pass the script once. Each parent creates its own URL for children.
   let sourceBlob,localURL
   const helpers=new Map()
   const detect=createDetector(tv,null,canFork?parallel:null)
   function parallel(data,width,height){
    return tv.photoJob({data,width,height},sendJob,threads)
   }
   function sendJob(job){
    return new Promise((resolve,reject)=>{
     const key=job.view
     let helper=helpers.get(key)
     if(!helper){
      if(sourceBlob&&!localURL)localURL=URL.createObjectURL(sourceBlob)
      helper=new Worker(localURL||self.location.href)
      helper.script=sourceBlob
      helpers.set(key,helper)
     }
     clearTimeout(helper.idle)
     const timeout=setTimeout(fail,30000)
     function retire(){
      helpers.delete(key)
      helper.terminate()
      if(!helpers.size&&localURL){URL.revokeObjectURL(localURL);localURL=null}
     }
     function fail(){
      clearTimeout(timeout)
      retire()
      reject(Error('Unavailable photo worker'))
     }
     helper.onmessage=e=>{
      clearTimeout(timeout)
      helper.onmessage=helper.onmessageerror=helper.onerror=null
      helper.idle=setTimeout(retire,15000)
      resolve(e.data)
     }
     helper.onmessageerror=fail
     helper.onerror=e=>{e.preventDefault();fail()}
     try{helper.postMessage({...job,script:helper.script});helper.script=null}catch{fail()}
    })
   }
   let ctx,detector,detectPhoto
   async function detectGPU(frame,opts,revision,floor){
    if(!navigator.gpu)throw Error('WebGPU unavailable in worker')
    detector??=new VideoGPU(tv)
    if(!opts.fast){
     detectPhoto??=createDetector(tv,(...args)=>detector.photo(...args))
     return detectPhoto(frame,opts,revision,floor)
    }
    const boxes=await detector.run(frame.data,frame.width,frame.height,{...opts,time:null})
    return {boxes,reused:false}
   }
   self.onmessageerror=()=>self.postMessage({useCanvas:true})
   self.onmessage=({data:{frame,opts,revision,floor,gpu,view,secondHeight,script}})=>{
    if(script)sourceBlob=script
    const {width,height,source}=frame
    const fail=e=>{setTimeout(()=>{throw e},0)}
    if(view!==undefined){
     return Promise.resolve(tv.photoJob(frame,sendJob,threads,view,secondHeight))
      .then(boxes=>self.postMessage(boxes)).catch(fail)
    }
    if(source)try{
     if(!ctx||ctx.canvas.width!==width||ctx.canvas.height!==height)
      ctx=new OffscreenCanvas(width,height).getContext('2d',{willReadFrequently:true})
     ctx.drawImage(source,0,0,width,height)
     frame=ctx.getImageData(0,0,width,height)
    }catch{
     self.postMessage({useCanvas:true})
     return
    }finally{source.close()}
    const t=performance.now()
    const send=result=>self.postMessage({...result,time:opts.time,ms:performance.now()-t,width,height})
    if(!gpu){
     const result=detect(frame,opts,revision,floor)
     return result.then?result.then(send).catch(fail):send(result)
    }
    detectGPU(frame,opts,revision,floor).then(result=>send({...result,gpu:true}),async()=>{
     // The worker still owns these pixels. Retry this frame on the CPU.
     detector=detectPhoto=null
     send({...await detect(frame,opts,revision,floor),gpu:false})
    }).catch(fail)
   }`
  const script=new Blob([$('engineCode').textContent,'\n',logic],{type:'text/javascript'})
  const path=URL.createObjectURL(script)
  try{worker=new Worker(path);worker.script=script;workerPath=path}catch(e){URL.revokeObjectURL(path);throw e}
  const id=epoch
  updateGPU()
  worker.onmessage=({data})=>{
   if(id!==epoch)return
   if(data.useCanvas){planar=false;busy=false;clock=null;return}
   if(data.gpu===false){
    gpuFailed=true
    updateGPU()
   }else if(data.gpu&&gpuEpoch!==id){
    gpuEpoch=id
    updateGPU()
   }
   finish(data)
  }
  worker.onerror=e=>{
   if(id!==epoch)return
   e.preventDefault()
   cancelInference();workerFailed=true
   updateGPU()
   if(!playing)predict()
  }
 }
 busy=true
 // Playing frames are single-use. The paused frame remains available to
 // the controls, so keep its pixel buffer in the main thread.
 worker.postMessage({frame:data,opts,revision,floor,gpu:useGPU(),script:worker.script},playing?[data.source||data.data.buffer]:[])
 worker.script=null
}
function infer(data,time){
 const mode=$('verify').value
 const verify=mode==='support'?'support':mode!=='off'
 const opts={fast:playing,mix:preferMix,crowds:true,extended:extended&&!playing,verify,threshold:+$('threshold').value,time}
 if(!workerFailed){
  try{processFrame(data,opts);return}catch{
   cancelInference()
   if(data.source){planar=false;clock=null;return}
   workerFailed=true;updateGPU()
  }
 }
 const t=performance.now(),{width,height}=data
 localDetect??=frameDetector(engine)
 const result=localDetect(data,opts,revision,floor)
 finish({...result,time,ms:performance.now()-t,width,height})
}
function press(id,f){$(id).setAttribute('aria-pressed',String(f))}
function error(t=''){$('error').textContent=t}
function controls(){
 $('skip').hidden=$('restart').hidden=!video||!sample?.video
 const people=$('person').checked
 updateGPU()
 $('trail').disabled=!people||!video
 $('extended').disabled=!people||playing
 $('extended').checked=extended&&!playing
 $('verify').disabled=!people||playing||!extended
 $('verifyHint').hidden=$('verify').disabled
 const hint=$('verify').selectedOptions[0].dataset.hint
 if($('verifyHint').textContent!==hint)$('verifyHint').textContent=hint
 $('coverageHint').hidden=$('farHint').hidden=playing
 $('playingHint').hidden=!playing
 for(let k of ['threshold','restore','strict'])$(k).disabled=!people
 $('num').textContent=(+$('threshold').value).toFixed(2)
 $('pause').textContent=playing?'一時停止':'再生'
 $('caption').textContent=info
 $('player').hidden=!video
 $('seek').hidden=!!live
 $('cam').textContent=live?'カメラ停止':'カメラ'
 Array.from($('gallery').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(sample===bundle.scenes[i])))
}
const labelWidths=[]
function badge(x,y,str){
 pen.font='bold 12px monospace'
 const w=labelWidths[str.length]??=pen.measureText(str).width+8
 x=Math.min(Math.max(x,0),canvas.width-w);y=Math.max(0,y-16)
 pen.fillStyle=fg;pen.fillRect(x,y,w,16);pen.fillStyle='#101c1d';pen.fillText(str,x+4,y+12)
}
function render(res){
 pen.clearRect(0,0,canvas.width,canvas.height)
 let count=0
 const trail=$('trail').checked
 for(let [i,d] of res.entries()){
  pen.strokeStyle=fg;pen.lineWidth=1.35
  if(d.estimateAlpha!=null){
   pen.save()
   pen.globalAlpha=d.estimateAlpha
   pen.setLineDash([5,4])
   pen.strokeRect(d.x,d.y,d.w,d.h)
   pen.restore()
   continue
  }
  count++
  pen.strokeRect(d.x,d.y,d.w,d.h)
  if(trail&&d.trail?.length>1){
   pen.beginPath()
   for(let [a,b] of d.trail)pen.lineTo(a,b)
   if(playing)pen.lineTo(d.x+d.w/2,d.y+d.h/2)
   pen.lineWidth=2.5;pen.stroke()
  }
  badge(d.x,d.y,'P'+String(d.id||i+1).padStart(2,'0'))
 }
 const n=$('person').checked?String(count):'–'
 if($('people').textContent!==n)$('people').textContent=n
}
function videoTime(){return live?performance.now()/1000:video.currentTime}
function predict(delay=0){
 controls()
 // Changing playback settings must not starve the detector. Finish the
 // current job, then sample the newest frame with the newest settings.
 if(playing&&$('person').checked)return
 if(busy||reading)cancelInference()
 clearTimeout(debounce)
 if(!$('person').checked){
  overlay.reset();last=[];render(last);$('speed').textContent=''
  return
 }
 if(playing||!frame)return
 $('speed').textContent='検出中…'
 const run=()=>infer(frame,video?videoTime():null)
 if(delay)debounce=setTimeout(run,delay)
 else run()
}
function updateClock(){
 if(!live&&Number.isFinite(video.duration)&&video.duration>0){
  const seek=$('seek'),v=Math.round(1000*video.currentTime/video.duration)
  if(+seek.value!==v)seek.value=v
 }
 const s=live?'LIVE':video.currentTime.toFixed(1)+(Number.isFinite(video.duration)?' / '+Math.round(video.duration):'')+' s'
 if(clockText!==s){$('seconds').textContent=s;clockText=s}
}
function fit(surface,w,h,max){
 const k=Math.min(1,max/Math.max(w,h))
 w=Math.max(1,Math.round(w*k));h=Math.max(1,Math.round(h*k))
 if(surface.width!==w||surface.height!==h){surface.width=w;surface.height=h}
}
function layout(obj){
 const w=obj.videoWidth||obj.width,h=obj.videoHeight||obj.height
 if(!w||!h)return false
 $('size').textContent=w+' × '+h
 fit(canvas,w,h,video?640:1080)
 fit(over,w,h,video?640:1080)
 if(obj===video){
  canvas.hidden=true;video.hidden=false
  if(video.currentTime>.02)$('preview')?.remove()
  fit(probe,w,h,256)
 }
 return true
}
function take(obj){
 if(!layout(obj))return
 if(obj===video&&$('preview'))obj=$('preview')
 const {width:w,height:h}=canvas
 ctx.drawImage(obj,0,0,w,h)
 frame=ctx.getImageData(0,0,w,h)
 revision++
 if(video)updateClock()
 predict()
}
function endPlayback(){
 cancelAnimationFrame(raf)
 if(videoCallback)video?.cancelVideoFrameCallback?.(videoCallback)
 if(playing){last=[];render(last)}
 videoCallback=0;playing=false;clock=null;lastStamp=null;plane=null
 // Completed stills can reuse their workers. Revisions separate photos.
 if(busy||reading||video)cancelInference()
 else clearTimeout(debounce)
 overlay.reset()
}
function clearTracks(){
 engine.reset();overlay.reset();last=[];render(last)
}
function stop(){
 $('preview')?.remove()
 sourceAbort?.abort();sourceAbort=null
 endPlayback();gen++
 if(live)live.getTracks().forEach(t=>t.stop())
 if(video){video.pause();video.srcObject=null;video.replaceChildren();video.removeAttribute('src');video.load();video.remove();canvas.hidden=false}
 if(url)URL.revokeObjectURL(url)
 url=null;live=null;video=null;frame=null;scanSize=512;average=0
 planar=typeof VideoFrame!=='undefined'&&typeof OffscreenCanvas!=='undefined'&&typeof Worker!=='undefined'
 clearTracks();error();controls()
}
// Use the first YUV plane for motion instead of converting a full video
// frame to RGBA. Sample at pixel centers, expanding limited Y to 0..255.
function sampleLuma(bytes,layout,source,w,h){
 const {width:W,height:H}=source.visibleRect,{offset,stride}=layout
 const full=source.colorSpace.fullRange,gray=new Uint8Array(w*h)
 const sx=W/w,sy=H/h
 for(let y=0,i=0;y<h;y++){
  const v=Math.max(0,(y+.5)*sy-.5),j=v|0,fy=v-j
  const a=offset+j*stride,b=j+1<H?a+stride:a
  for(let x=0;x<w;x++,i++){
   const u=Math.max(0,(x+.5)*sx-.5),l=u|0,r=Math.min(W-1,l+1),fx=u-l
   const p=bytes[a+l]+fx*(bytes[a+r]-bytes[a+l])
   const q=bytes[b+l]+fx*(bytes[b+r]-bytes[b+l])
   const y0=p+fy*(q-p)
   // Round only within the byte range. Test the lower boundary before
   // adding .5 so its immediate floating-point predecessor stays zero.
   const value=full?y0:(y0-16)*255/219
   gray[i]=value<.5?0:Math.min(255,(value+.5)|0)
  }
 }
 return gray
}
// Keep at most one readback and one detection outstanding. VideoFrame
// transfers a reference to the same decoded frame the tracker sampled.
async function sampleNative(time,detect,w,h){
 let source
 try{
  source=reading=new VideoFrame(video)
  const size=source.allocationSize()
  if(!['I420','NV12','I422','I444'].includes(source.format)||source.rotation||source.flip||
     size>16*1024*1024){planar=false;return}
  if(!plane||plane.length<size)plane=new Uint8Array(size)
  const [layout]=await source.copyTo(plane)
  if(reading!==source||!playing||video.seeking||!$('person').checked)return
  const gray=sampleLuma(plane,layout,source,w,h)
  reading=null
  if(overlay.motion.pushGray(gray,w,h,time)){
   cancelInference();clearTracks();clock=null
  }
  if(detect&&!workerFailed){
   clock=time
   infer({source,width:mini.width,height:mini.height},time)
  }
 }catch(e){
  // A playing video may still be showing its poster before its first
  // decoded frame. Retry on the next callback instead of disabling native reads.
  if(!source&&e.name==='InvalidStateError'&&video.currentTime<.1)return
  if(!source||reading===source)planar=false
 }finally{
  if(reading===source)reading=null
  source?.close()
 }
}
function sampleVideo(){
 if(!video||video.seeking||video.readyState<2||!playing||reading)return
 const time=videoTime()
 if(lastStamp===null||$('preview'))layout(video)
 if(!$('person').checked)return
 // Bound readbacks under load. Reuse the detector surface if this frame
 // also needs inference, so the video is sampled only once per frame.
 const detect=!busy&&(clock===null||time<clock||time-clock>=1/20)
 if(!detect&&lastStamp!==null&&time>=lastStamp&&time-lastStamp<(scanSize<=448?1/16:1/32))return
 lastStamp=time
 const {width:w,height:h}=probe
 if(detect)fit(mini,video.videoWidth,video.videoHeight,workerFailed?320:scanSize)
 if(planar&&!workerFailed){
  sampleNative(time,detect,w,h)
  return
 }
 if(detect)miniCtx.drawImage(video,0,0,mini.width,mini.height)
 probeCtx.drawImage(detect?mini:video,0,0,w,h)
 if(overlay.motion.push(probeCtx.getImageData(0,0,w,h).data,w,h,time)){
  cancelInference();clearTracks();clock=null
 }
 if(detect){
  clock=time
  infer(miniCtx.getImageData(0,0,mini.width,mini.height),time)
 }
}
function tick(){
 if(!video||!playing)return
 if(!video.seeking){
  if(!video.requestVideoFrameCallback&&(lastStamp===null||videoTime()-lastStamp>=1/30))sampleVideo()
  updateClock()
  if($('person').checked)render(overlay.frame(videoTime()))
 }
 raf=requestAnimationFrame(tick)
}
function startPlayback(){
 cancelInference()
 playing=true;clock=null;lastStamp=null;frame=null
 overlay.reset();controls()
 if(layout(video)&&last.length)overlay.observe(last,videoTime(),probe.width/canvas.width,probe.height/canvas.height)
 const v=video
 function onFrame(){
  if(!playing||v!==video)return
  sampleVideo()
  videoCallback=v.requestVideoFrameCallback(onFrame)
 }
 if(v.requestVideoFrameCallback)videoCallback=v.requestVideoFrameCallback(onFrame)
 tick()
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
// Prefer the existing MediaSource queue in Chromium. Native HLS there
// refetches the first segment on startup and on a seek back to the start.
// Keep native HLS on Safari and when the codec isn't supported in MSE.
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
 const mse=window.MediaSource?.isTypeSupported(type)
 const chromium=navigator.userAgentData?.brands?.some(b=>b.brand==='Chromium')
 if(v.canPlayType('application/vnd.apple.mpegurl')&&!(mse&&chromium)){
  v.src=root+'index.m3u8'
 }else if(mse){
  const ms=new MediaSource()
  ms.addEventListener('sourceopen',async()=>{
   if(gen!==current||ms.sourceBuffers.length)return
   try{
    const buf=ms.addSourceBuffer(type)
    // The sample's first presentation timestamp is 80 ms after decode
    // time. Align frame 800 with the cut at 32 s, just as in native HLS.
    buf.timestampOffset=-.08
    ms.duration=66
    let fetching=false,init=false
    const have=i=>{
     for(let k=0;k<buf.buffered.length;k++){
      if(buf.buffered.start(k)<=6*i+.5&&buf.buffered.end(k)>6*i+5.5)return true
     }
     return false
    }
    async function pump(){
     // A seek into a gap can reopen an ended source via appendBuffer.
     if(current!==gen||fetching||buf.updating||ms.readyState==='closed')return
     const start=Math.min(10,Math.floor(v.currentTime/6))
     let i=start
     while(i<parts.length&&have(i))i++
     if(init&&(i===parts.length||i>start+2)){
      // A forward seek may have skipped earlier segments. End the
      // stream once the tail is buffered so the video can still loop.
      if(i===parts.length&&ms.readyState==='open')ms.endOfStream()
      return
     }
     fetching=true
     try{
      const bytes=await read(init?parts[i]:'init.mp4')
      if(current!==gen)return
      buf.appendBuffer(bytes);init=true
     }catch(e){
      if(gen===current){v.pause();endPlayback();controls();error('動画の読み込みに失敗しました。横断歩道を選び直してください。')}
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
 stop()
 const current=gen
 sample=isSample?input:null
 credit(sample)
 frame=null;last=[];render(last);$('speed').textContent=''
 $('splash').hidden=!isSample
 if(isSample)$('splash').textContent='読み込み中…'
 info=isSample?'渋谷　/　'+input.name+'　'+(input.video?'動画':'写真'):camera?'カメラ':input.name.slice(0,32)
 try{
  if(camera||sample?.video||(!isSample&&input.type.startsWith('video/'))){
   if(camera){
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:960},audio:false})
    if(gen!==current){stream.getTracks().forEach(t=>t.stop());return}
    live=stream
   }
   const v=video=document.createElement('video');v.muted=true;v.playsInline=true
   v.hidden=true;v.disablePictureInPicture=true;canvas.after(v)
   v.onended=()=>{if(gen===current){endPlayback();take(v);controls()}}
   v.onseeking=()=>{if(gen===current){cancelInference();clearTracks();frame=null;clock=null;lastStamp=null}}
   v.onseeked=()=>{if(current===gen){if(playing)sampleVideo();else take(v)}}
   if(camera)v.srcObject=live
   else if(sample?.video){
    v.loop=true
    v.onerror=()=>{if(current===gen){endPlayback();controls();error('動画を再生できません。下の写真もお試しください。')}}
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
   $('splash').hidden=true;startPlayback()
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
  video.pause();endPlayback()
  if(video.readyState>=2&&!video.seeking)take(video)
 }
 else{
  const v=video,id=gen
  if(v.ended){v.currentTime=0;engine.reset()}
  try{await v.play()}catch(e){if(id===gen&&e.name!=='AbortError')error('再生できませんでした。');return}
  if(id!==gen||v.paused||playing)return
  startPlayback()
 }
 controls()
}
$('seek').oninput=()=>{if(video&&Number.isFinite(video.duration))video.currentTime=+$('seek').value*video.duration/1000}
$('cam').onclick=()=>{if(live){stop();info='カメラ停止中';controls()}else openMedia(null,false,true)}
$('person').oninput=()=>{clearTracks();predict()}
function changeThreshold(delay=0){
 if(playing){
  const score=+$('threshold').value
  last=last.filter(d=>d.score>=score)
  overlay.threshold(score)
  render(overlay.frame(videoTime()))
 }
 predict(delay)
}
$('threshold').oninput=()=>changeThreshold(90)
$('extended').oninput=()=>{
 extended=$('extended').checked
 engine.reset()
 predict()
}
$('mix').oninput=()=>{
 preferMix=$('mix').checked
 engine.reset()
 predict()
}
$('verify').oninput=()=>{
 engine.reset()
 predict()
}
$('gpu').oninput=()=>{
 gpuFailed=false
 cancelInference()
 if(playing){
  clock=lastStamp=null;average=0
  $('speed').textContent='検出中…'
  updateGPU()
 }else predict()
}
$('trail').oninput=()=>{if(!playing)render(last)}
$('restore').onclick=()=>{$('threshold').value=.7;changeThreshold()}
$('strict').onclick=()=>{$('threshold').value=1.2;changeThreshold()}
$('load').onclick=()=>$('pick').click()
$('pick').onchange=()=>{
 const file=$('pick').files[0]
 if(file)openMedia(file)
 $('pick').value=''
}
for(let n of ['dragover','dragleave','drop'])window.addEventListener(n,e=>{
 e.preventDefault()
 $('stage').classList.toggle('over',n==='dragover')
 if(n==='drop'&&e.dataTransfer.files.length)openMedia(e.dataTransfer.files[0])
})
window.addEventListener('pagehide',stop)
window.addEventListener('pageshow',e=>{if(e.persisted&&sample?.video)openMedia(sample,true,false,true)})
$('bytes').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([model],{type:'application/octet-stream'}));a.download='vision-5k-v26.bin';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500)
}
$('byte-link').onclick=()=>{$('model-size').open=true}
if(location.hash==='#model-size')$('model-size').open=true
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
 $('selection').querySelector('span').textContent='動画と写真を切り替える'
}
for(let row of bundle.scenes){
 const n=document.createElement('button')
 const img=document.createElement('img'),label=document.createElement('div')
 img.alt='';img.src=row.img
 label.textContent=row.name
 if(bundle.pages){
   const chip=document.createElement('small')
   chip.textContent=row.video?'▶ 1:06':'写真'
   label.append(chip)
 }
 n.append(img,label)
 n.onclick=()=>openMedia(row,true);$('gallery').append(n)
}
if(bundle.scenes.length)openMedia(bundle.scenes[0],true,false,true)
else{$('selection').hidden=true;$('splash').hidden=false;controls()}
})()
