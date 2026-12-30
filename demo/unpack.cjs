// Extract the supplied sample files into a clean project. Never execute the page.
const fs=require('fs'),s=fs.readFileSync(process.argv[2],'utf8')
const data=JSON.parse(s.split('const bundle=')[1].split(';\n')[0])
if(data.scenes.length!==8)throw Error('Use the 8-sample demo')
fs.mkdirSync('scenes',{recursive:true})
for(let k of ['street','331','339','528','1221','1416','652','1000']){
 const f=k==='street'?'street.webp':'scenes/'+k+'.webp'
 const bytes=Buffer.from(data.scenes.find(o=>o.key===k).img.split(',')[1],'base64')
 if(fs.existsSync(f)){
  if(!fs.readFileSync(f).equals(bytes))throw Error('File already exists '+f)
 }else fs.writeFileSync(f,bytes,{flag:'wx'})
}

if(data.gallery){
 const f='scenes/yolo.json'
 if(fs.existsSync(f)){
  if(JSON.stringify(JSON.parse(fs.readFileSync(f)))!==JSON.stringify(data.gallery))throw Error('File already exists '+f)
 }else fs.writeFileSync(f,JSON.stringify(data.gallery),{flag:'wx'})
}
