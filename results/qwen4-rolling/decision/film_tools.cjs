const fs = require('node:fs'),
  path = require('node:path'),
  { spawn } = require('node:child_process'),
  { once } = require('node:events')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const W = 1920,
  H = 1080,
  fps = 25
const canvas = createCanvas(W, H),
  ctx = canvas.getContext('2d')
const ink = '#0c1721',
  paper = '#f5f8fb',
  gray = '#bfd1dd',
  line = '#314855',
  mint = '#6ce0bf',
  gold = '#ffd171',
  panel = '#152837',
  coral = '#ffae91'
const names = [
  '汤罐头',
  '烧烤酱',
  '黄油',
  '布丁',
  '奶油奶酪',
  '番茄沙司瓶',
  '牛奶',
  '橙汁',
  '沙拉酱',
  '番茄酱罐',
]
const words = [
  ...names.map((t) => '拿' + t),
  '把手里的物品放回原位',
  '放进篮子',
  '暂停',
  '放到篮旁',
]
const box = (x, y, w, h, c, r = 0) => {
  ctx.fillStyle = c
  ctx.beginPath()
  ctx.roundRect(x, y, w, h, r)
  ctx.fill()
}
function text(t, x, y, s, c = paper, b = false, a = 'left', n = 1800) {
  ctx.font = (b ? 'bold ' : '') + s + 'px "Noto Sans CJK SC"'
  ctx.fillStyle = c
  ctx.textAlign = a
  ctx.textBaseline = 'middle'
  const wid = ctx.measureText(t).width
  if (wid > n || (a === 'left' && x + wid > W)) throw Error(t + ' ' + wid)
  ctx.fillText(t, x, y)
}
function circle(x, y, r, c, w) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, 2 * Math.PI)
  if (w) {
    ctx.lineWidth = w
    ctx.strokeStyle = c
    ctx.stroke()
  } else {
    ctx.fillStyle = c
    ctx.fill()
  }
}
function header(h, s, k, right) {
  box(0, 0, W, H, ink)
  text('QWEN4    /    LIBERO-OMNIDUPLEX', 60, 39, 24, mint, true)
  text(k, 1858, 39, 25, gray, true, 'right')
  box(60, 68, 1798, 2, line)
  text(h, 60, 123, 50, paper, true, 'left', 1430)
  text(right, 1858, 122, 30, gray, true, 'right')
  text(s, 61, 184, 30, gray)
}

function encoder(movie) {
  const ff = spawn(
    'ffmpeg',
    [
      '-v',
      'error',
      '-nostdin',
      '-y',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-s',
      '1920x1080',
      '-r',
      String(fps),
      '-i',
      '-',
      '-an',
      '-c:v',
      'libx264',
      '-threads',
      '6',
      '-preset',
      'fast',
      '-crf',
      '16',
      '-pix_fmt',
      'yuv420p',
      '-movflags',
      '+faststart',
      movie,
    ],
    { stdio: ['pipe', 'ignore', 'inherit'] },
  )
  const closed = once(ff, 'close')
  async function feed(n) {
    const u = canvas.data()
    for (let t = 0; t < n; t++)
      if (!ff.stdin.write(u)) await once(ff.stdin, 'drain')
  }

  return { ff, closed, feed }
}
module.exports = {
  encoder,
  loadImage,
  W,
  H,
  fps,
  canvas,
  ctx,
  ink,
  paper,
  gray,
  line,
  mint,
  gold,
  panel,
  coral,
  names,
  words,
  box,
  text,
  circle,
  header,
}
