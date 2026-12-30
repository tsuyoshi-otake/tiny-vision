const fs = require('node:fs')
const sharp = require('sharp')
const TinyVision = require('./release/tiny-vision-3k-v8.js')

const model = new TinyVision(fs.readFileSync('release/vision-3k-v8.bin'))

async function main() {
  const { data, info } = await sharp(process.argv[2])
    .rotate().toColourspace('srgb').ensureAlpha().raw()
    .toBuffer({ resolveWithObject: true })

  const objects = model.run(data, info.width, info.height, {
    masks: true,
    cars: true,
    threshold: 0.70
  })

  for (const { label, x, y, w, h, score, mask } of objects) {
    console.log({ label, x, y, w, h, score, maskBytes: mask?.length })
  }
}

main().catch(error => {
  console.error(error)
  process.exitCode = 1
})
