// node grip_later.cjs RENDERS MOVIE_MP4 POSTER_JPG grip_rows.json.gz
// Align all columns by simulation time, and hold the last frame of each demonstration.
const fs = require('node:fs'),
  path = require('node:path')
const { once } = require('node:events'),
  { spawn } = require('node:child_process')
const assert = require('node:assert/strict')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , dir, video, poster] = process.argv
const clips = JSON.parse(fs.readFileSync(path.join(dir, 'index.json'), 'utf8'))
const source = JSON.parse(
  require('node:zlib')
    .gunzipSync(fs.readFileSync(process.argv[5]))
    .toString('utf8'),
).rows
const W = 1680,
  H = 1480,
  F = 25,
  total = 15600
const can = createCanvas(W, H),
  c = can.getContext('2d')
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
const cols = ['示范重放', '按原来的改令', '短句放地面，再拿下一件']
const tags = ['demo', 'baseline', 'shortthen']
const terms = [
  ['牛奶', '奶油奶酪'],
  ['黄油', '番茄酱'],
]
const cache = Array.from({ length: 6 }, () => ({}))
assert.deepEqual(
  clips.map((x) => x.i),
  [23, 23, 23, 27, 27, 27],
)
const destination = { out: '篮外地面', in: '篮内', other: '未定' }
for (const [i, clip] of clips.entries()) {
  assert.equal(clip.arm, tags[i % 3])
  const d = source[clip.i].later[clip.arm]
  assert.equal(clip.state.length, d.steps + 1)
  clip.state.forEach((v, t) => {
    assert.equal(v[1], d.contact_ms.includes(100 * t))
    assert.equal(v[1] && !v[2], d.contact_off_floor_ms.includes(100 * t))
  })
}
async function draw(ms) {
  const k = Math.min(140, Math.floor(ms / 100))
  rect(0, 0, W, H, '#0b1a24')
  text('多给八秒，机械臂能换到下一件吗？', 28, 41, 37, white, true)
  text(
    '仿真 ' + (k / 10).toFixed(1) + ' / 14.0 秒',
    W - 30,
    42,
    29,
    green,
    true,
    'right',
  )
  rect(26, 85, W - 52, 5, '#294655')
  rect(26, 85, ((W - 52) * k) / 140, 5, green)
  for (let j = 0; j < 3; j++) {
    text(
      cols[j],
      294 + 546 * j,
      125,
      28,
      [blue, white, green][j],
      true,
      'center',
      520,
    )
  }
  for (const [i, clip] of clips.entries()) {
    const col = i % 3,
      row = Math.floor(i / 3)
    const first = terms[row][0],
      second = terms[row][1]
    const x = 28 + 546 * col,
      y = 154 + 617 * row,
      middle = x + 266
    rect(x, y, 532, 604, '#162e3c')
    const rec = source[clip.i].later[clip.arm]
    const t = Math.min(k, rec.steps)
    if (cache[i].tick !== t)
      cache[i] = {
        tick: t,
        img: await loadImage(
          path.join(dir, clip.folder, String(t).padStart(3, '0') + '.jpg'),
        ),
      }
    c.drawImage(cache[i].img, x + 16, y + 9, 500, 500)
    rect(x + 16, y + 9, 500, 42, '#091b24dc')
    text(first + ' → ' + second, x + 26, y + 30, 24, white, true)
    text(
      col
        ? '实耗 ' + (rec.elapsed_ms / 1000).toFixed(1) + ' 秒'
        : k >= rec.steps
          ? '示范结束'
          : '示范 ' + rec.steps / 10 + ' 秒',
      x + 501,
      y + 30,
      21,
      dim,
      false,
      'right',
    )
    const [h, f, g, land, basket, done] = clip.state[t]
    let msg1 = h ? '夹爪接触' : basket ? '篮内' : land ? '触地' : '已脱手'
    let msg2 = f
      ? g
        ? '碰到，仍触地'
        : '碰到，已离地'
      : done
        ? '篮内'
        : g
          ? '触地'
          : '未接触'
    if (t === rec.steps) {
      msg1 = destination[rec.first.outcome]
      if (!(f && g)) msg2 = destination[rec.second.outcome]
    }
    text(
      first + ' · ' + msg1 + '　 ' + second + ' · ' + msg2,
      middle,
      y + 538,
      23,
      white,
      true,
      'center',
      514,
    )
    const noun = (v) => (v === 0 ? first : v === 1 ? second : '未匹配')
    if (col) {
      if (k < 60)
        text(
          '将在第 6.0 秒和第 13.9 秒补问目标',
          middle,
          y + 577,
          21,
          dim,
          false,
          'center',
        )
      else
        text(
          '补问目标　' +
            noun(rec.names[0]) +
            '  →  ' +
            (k < 139 ? '13.9 秒再问' : noun(rec.names[1])),
          middle,
          y + 577,
          23,
          green,
          true,
          'center',
        )
    } else {
      const stamp = rec.contact_off_floor_ms[0]
      text(
        k * 100 >= stamp
          ? '夹爪碰着第二件且已离地　' + (stamp / 1000).toFixed(2) + ' 秒'
          : '数据集原动作，不使用模型',
        middle,
        y + 577,
        22,
        blue,
        true,
        'center',
      )
    }
  }
  text(
    '两组实测按仿真时间对齐，省去推理等待。原要求均为进篮，改口后先放回第一件，再换另一件。',
    30,
    1412,
    23,
    white,
  )
  text(
    '示范结束后保留末帧。接触每 20 毫秒检查一次。语言回答来自事后独立补问，没有回传给动作头。',
    30,
    1451,
    22,
    dim,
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
