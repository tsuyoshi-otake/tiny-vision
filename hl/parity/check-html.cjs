// Open each self-contained page as a local file and load one dev JPEG.
'use strict'
const {chromium}=require('playwright'),path=require('node:path')
const assert=require('node:assert/strict'),{pathToFileURL}=require('node:url')
async function check(){
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/bin/chromium',
  headless:true,args:['--disable-background-networking','--disable-gpu']})
 try{
  const results=[]
  for(const file of ['../../release/tiny-vision-5k-v26.2.html','tiny-vision-5k-v26.3.html']){
   const context=await browser.newContext({offline:true,serviceWorkers:'block'})
   const page=await context.newPage(),errors=[]
   page.on('pageerror',e=>errors.push(e.message))
   await page.goto(pathToFileURL(path.resolve(__dirname,file)).href)
   await page.locator('#pick').setInputFiles(path.resolve(process.argv[2],'data','000000313762.jpg'))
   await page.waitForFunction(()=>/ms.*検出/.test(document.getElementById('speed').textContent),null,{timeout:60000})
   const people=await page.locator('#people').textContent()
   assert.match(people,/^\d+$/)
   assert.deepEqual(errors,[])
   results.push({title:await page.title(),people:+people})
   await context.close()
  }
  assert.equal(results[0].people,results[1].people)
  assert.match(results[1].title,/26\.3 HL/)
  console.log(JSON.stringify({chromium:browser.version(),id:313762,results}))
 }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
