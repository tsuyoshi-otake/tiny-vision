const fs = require('node:fs')
const sharp = require('sharp')
const TinyVision = require('./release/tiny-vision-5k-v25.2.js')

const model = new TinyVision(fs.readFileSync('release/vision-5k-v25.bin'))

async function main() {
  const { data, info } = await sharp(process.argv[2])
    .rotate().toColourspace('srgb').ensureAlpha().raw()
    .toBuffer({ resolveWithObject: true })

  const objects = model.run(data, info.width, info.height, {
    threshold: 0.70
  })

  for (const { label, x, y, w, h, score } of objects) {
    console.log({ label, x, y, w, h, score })
  }
}

main().catch(error => {
  console.error(error)
  process.exitCode = 1
})
