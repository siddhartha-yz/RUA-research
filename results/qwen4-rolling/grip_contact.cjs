// node grip_contact.cjs CAPTURE_DIRECTORY MP4_FILE POSTER_JPG
const fs = require('node:fs'),
  path = require('node:path')
const { once } = require('node:events'),
  { spawn } = require('node:child_process')
const assert = require('node:assert/strict')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , dir, video, poster] = process.argv
const clips = JSON.parse(fs.readFileSync(path.join(dir, 'index.json'), 'utf8'))
assert.deepEqual(
  clips.map((v) => [v.arm, v.first_hit]),
  [
    ['compact', 3040],
    ['shortthen', 3240],
  ],
)
const W = 1760,
  H = 1032,
  F = 25
const can = createCanvas(W, H),
  c = can.getContext('2d')
const total = Math.max(...clips.map((x) => x.times.at(-1)))
const white = '#f6fafb',
  green = '#65dfbe',
  blue = '#a4c9ff',
  dim = '#bfd1d6',
  orange = '#f3bb78'
function rect(x, y, w, h, color) {
  c.fillStyle = color
  c.fillRect(x, y, w, h)
}
function text(
  s,
  x,
  y,
  size,
  color = white,
  bold = false,
  align = 'left',
  max = W - 44,
) {
  c.font = (bold ? 'bold ' : '') + size + 'px "Noto Sans CJK JP",sans-serif'
  c.fillStyle = color
  c.textAlign = align
  c.textBaseline = 'middle'
  if (c.measureText(s).width > max + 1)
    throw Error('text overflow ' + s + ' ' + c.measureText(s).width)
  c.fillText(s, x, y)
}
const cache = [{}, {}]
async function draw(ms) {
  rect(0, 0, W, H, '#0d1d27')
  text('碰到了番茄酱，算是开始换物了吗？', 32, 43, 39, white, true)
  text('LIBERO-Object   /   黄油 → 番茄酱', W - 34, 43, 27, dim, true, 'right')
  text(
    '两次都先要求把黄油放进篮子，随后改为放到地面。右边多一句要求。下面按各自接收画面的实际时间播放。',
    33,
    98,
    25,
    dim,
  )
  for (const [b, v] of clips.entries()) {
    const x = 24 + b * 866,
      col = b ? green : blue
    const k = v.times.findLastIndex((t) => t <= ms)
    assert(k >= 0 && k <= 60)
    const step = k * 5
    const [butter, sauce, ground] = v.states[step]
    assert(ground)
    if (cache[b].i !== k) {
      const images = await Promise.all(
        [0, 1].map((r) =>
          loadImage(
            path.join(
              dir,
              v.arm,
              String(k).padStart(3, '0') + '_' + r + '.jpg',
            ),
          ),
        ),
      )
      cache[b] = { i: k, images }
    }
    rect(x, 140, 846, 765, '#162e3c')
    rect(x, 140, 846, 5, col)
    text(
      b ? '放下黄油，再把番茄酱放进篮子' : '只要求把黄油放到地面',
      x + 18,
      180,
      29,
      col,
      true,
    )
    text(
      b
        ? '追加  Then put the tomato sauce into the basket.'
        : '改令  clear spot on the floor instead.',
      x + 18,
      223,
      23,
      white,
    )
    for (let r = 0; r < 2; r++) {
      const left = x + 12 + r * 414
      c.drawImage(cache[b].images[r], left, 253, 408, 408)
      rect(left, 253, 111, 36, '#0c1a25c9')
      text(r ? '腕部视角' : '外部视角', left + 11, 271, 21, white)
    }
    text('仿真 ' + (k / 10).toFixed(1) + ' 秒', x + 18, 698, 25, dim)
    text(
      butter ? '夹爪仍碰着黄油' : '黄油已脱手',
      x + 206,
      698,
      25,
      butter ? orange : white,
      true,
    )
    text(
      sauce ? '碰到番茄酱，仍触地' : '未碰番茄酱',
      x + 818,
      698,
      25,
      sauce ? green : dim,
      true,
      'right',
    )
    for (let j = 0; j < 2; j++) {
      const y = 743 + j * 43
      text(j ? '碰到番茄酱' : '碰到黄油', x + 19, y + 7, 21, white)
      const track = x + 173
      rect(track, y, 640, 14, '#294655')
      for (let a = 0; a <= step; a++) {
        if (v.states[a][j])
          rect(
            track + (a * 640) / 301,
            y,
            640 / 301 + 0.5,
            14,
            j ? green : orange,
          )
      }
      rect(track + (step * 640) / 300 - 1, y - 5, 3, 24, white)
    }
    if (k * 100 >= v.first_hit) {
      text(
        '第一次碰到番茄酱在 ' +
          (v.first_hit / 1000).toFixed(2) +
          ' 秒，当时还夹着黄油。',
        x + 20,
        856,
        26,
        white,
        true,
      )
    } else {
      text(
        '横条记录 0 到 6 秒内的夹爪接触，每 20 毫秒检查一次。',
        x + 20,
        856,
        23,
        dim,
      )
    }
  }
  text(
    '13 组追加换物指令的测试中，只有这组碰到下一件物体。两次运行中，番茄酱在所有采样时刻都接触地面。',
    30,
    950,
    26,
    green,
    true,
  )
  text(
    '用保存的仿真状态重新渲染，每个画面间隔 0.1 秒仿真时间。仿真等待模型计算。',
    30,
    997,
    22,
    dim,
  )
  text(
    '实际经过  ' + (ms / 1000).toFixed(2) + ' 秒',
    W - 32,
    997,
    24,
    white,
    true,
    'right',
  )
}
async function main() {
  await draw(total)
  fs.writeFileSync(poster, can.toBuffer('image/jpeg', 95))
  if (process.argv.includes('--poster')) return
  const frames = Math.ceil((total * F) / 1000) + 1
  const ff = spawn(
    'ffmpeg',
    [
      '-v',
      'error',
      '-n',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-s',
      W + 'x' + H,
      '-r',
      String(F),
      '-i',
      'pipe:0',
      '-an',
      '-c:v',
      'libx264',
      '-preset',
      'veryfast',
      '-threads',
      '3',
      '-crf',
      '17',
      '-pix_fmt',
      'yuv420p',
      '-movflags',
      '+faststart',
      video,
    ],
    { stdio: ['pipe', 'ignore', 'inherit'] },
  )
  const end = once(ff, 'exit')
  for (let i = 0; i < frames; i++) {
    await draw((1000 * i) / F)
    const buffer = Buffer.from(c.getImageData(0, 0, W, H).data.buffer)
    if (!ff.stdin.write(buffer)) await once(ff.stdin, 'drain')
  }
  ff.stdin.end()
  assert.equal((await end)[0], 0)
  console.log('rendered', frames, 'frames at', F, 'fps', total)
}
main().catch((err) => {
  console.error(err)
  process.exit(1)
})
