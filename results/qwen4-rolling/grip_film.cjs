// node grip_film.cjs LIVE_DIR PHYSICS_JSON OUTPUT_MP4 POSTER_JPG
// Each camera frame is paired with its actual arrival time. No simulated time
// interpolation, generated motion or removed pauses. All three start at first RGB.
const fs = require('node:fs')
const path = require('node:path')
const { once } = require('node:events')
const { spawn } = require('node:child_process')
const assert = require('node:assert/strict')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , root, phys, video, poster] = process.argv
const read = (f) => JSON.parse(fs.readFileSync(f, 'utf8'))
const matrix = process.argv.includes('--matrix')
const names = matrix
  ? ['keep', 'baseline', 'read_10_old', 'read_10']
  : ['baseline', 'hold_10', 'read_10']
const titles = ['改令后照常控制', '第一秒禁止松手', '只换读回的移动记录']
const notes = [
  '模型自己决定移动和开合',
  '手臂仍由模型控制，之后解除限制',
  '前十次用示范的平移记录，动作仍由模型发出',
]
const colors = ['#a9c6fd', '#ffd18a', '#66e0bf']
const W = 1728,
  H = matrix ? 1104 : 996,
  F = 25
const can = createCanvas(W, H),
  c = can.getContext('2d')
const fg = '#f0f5f6',
  mid = '#b7c8d0',
  bg = '#101c24',
  line = '#354550'
const data = read(phys)
const clips = names.map((name) => {
  const d = path.join(root, name, 'film'),
    s = read(path.join(d, 'index.json'))
  const a = data.find((x) => x.name === name)
  assert.equal(a.n, 130)
  assert.equal(s.wall_ms[0][0], 0)
  assert(s.status.length === 131 && s.wall_ms.length === 130)
  assert(s.end_ms > s.wall_ms[129][2])
  assert(a.cheese_touch_ms[0] === null && !a.assessment.new)
  return { ...s, ...a, d, idx: -1 }
})
assert.deepEqual(
  clips.map((x) => x.first_open),
  matrix ? [4, 4, 36, 39] : [4, 10, 39],
)
assert.deepEqual(
  clips.map((x) => x.milk_inside_samples),
  matrix ? [5, 5, 0, 0] : [5, 5, 0],
)
assert.equal(clips[2].milk_floor_samples, 5)
const total = Math.max(...clips.map((x) => x.end_ms))
function fill(x, y, w, h, color) {
  c.fillStyle = color
  c.fillRect(x, y, w, h)
}
function txt(t, x, y, size, color = fg, bold = false, right = false, max = W) {
  c.font = (bold ? 'bold ' : '') + size + 'px "Noto Sans CJK JP", sans-serif'
  c.textAlign = right ? 'right' : 'left'
  c.textBaseline = 'middle'
  c.fillStyle = color
  if (c.measureText(t).width > max + 1)
    throw Error('too wide ' + t + ' ' + c.measureText(t).width)
  c.fillText(t, x, y)
}
async function column(s, k, ms) {
  const x = 24 + k * 568,
    col = colors[k]
  let j = 0
  while (j < 129 && s.wall_ms[j + 1][0] <= ms) j++
  if (ms >= s.end_ms) j = 130
  const issued = j < 130 && ms >= s.wall_ms[j][2]
  const t = j === 130 ? 129 : issued ? j : j - 1
  const [milk, cheese, floor, basket, inside] = s.status[j]
  const contact = milk
    ? '手指接触牛奶'
    : inside
      ? '牛奶在篮内'
      : floor
        ? '牛奶在地面'
        : '牛奶已脱手'
  if (s.idx !== j) {
    s.pic = await loadImage(path.join(s.d, String(j).padStart(3, '0') + '.jpg'))
    s.idx = j
  }
  fill(x, 123, 544, 754, '#192934')
  fill(x, 123, 544, 4, col)
  txt(['01', '02', '03'][k], x + 16, 155, 21, col, true)
  txt(titles[k], x + 64, 155, 26, fg, true, false, 463)
  txt(notes[k], x + 16, 193, 20, mid, false, false, 512)
  c.drawImage(s.pic, x, 216, 544, 544)
  fill(x, 710, 544, 50, '#0a141bdd')
  txt(contact, x + 16, 734, 21, col, true, false, 255)
  txt(
    '仿真 ' + (j / 10).toFixed(1) + ' 秒',
    x + 526,
    734,
    20,
    fg,
    false,
    true,
    250,
  )
  const first = s.wall_ms[s.first_open][2]
  const last = s.milk_touch_ms[1] / 1000
  const live =
    j === 130
      ? '本路结束'
      : t < 0
        ? '等待首条命令'
        : s.grip[t] > 0
          ? '最近命令　夹紧'
          : '最近命令　张开'
  txt(live, x + 16, 785, 20, fg, true, false, 300)
  txt(
    ms < first
      ? '尚未下令张开'
      : '首次下令张开　' + (s.first_open / 10).toFixed(1) + ' 秒',
    x + 526,
    785,
    19,
    mid,
    false,
    true,
    249,
  )
  txt(
    j / 10 > last
      ? '最后接触牛奶　' + last.toFixed(2) + ' 秒'
      : '手指还在接触牛奶',
    x + 16,
    826,
    19,
    mid,
    false,
    false,
    285,
  )
  txt(
    cheese ? '碰到奶油奶酪' : '未碰奶油奶酪',
    x + 526,
    826,
    19,
    mid,
    false,
    true,
    216,
  )
  fill(x + 16, 856, 512, 4, line)
  fill(x + 16, 856, 512 * Math.min(ms / s.end_ms, 1), 4, col)
}
async function four(ms) {
  fill(0, 0, W, H, bg)
  txt('不改口，牛奶也会被搬到篮外吗？', 24, 40, 36, fg, true)
  txt(
    '四次从同一姿态开始。换列只改用户说的话，换行只改动作头读到的移动记录。',
    26,
    91,
    23,
    mid,
  )
  txt('QWEN4　 /　 LIBERO　 ·　 16', W - 24, 33, 20, '#74dabc', true, true)
  txt(
    '实际经过 ' + (ms / 1000).toFixed(2) + ' 秒　｜　1× 原速',
    W - 24,
    86,
    24,
    fg,
    true,
    true,
  )
  txt('动作头读到的上一步', 24, 151, 23, mid, true)
  txt('只给原令　把牛奶放进篮子', 348, 151, 25, fg, true, false, 640)
  txt(
    '收到改令　先放回牛奶，再把奶油奶酪放进篮子',
    1033,
    151,
    25,
    fg,
    true,
    false,
    665,
  )
  for (let r = 0; r < 2; r++) {
    const y = 188 + 404 * r,
      col = colors[2 * r]
    fill(24, y, 298, 388, '#1c2c37')
    fill(24, y, 6, 388, col)
    txt(
      r ? '换成示范记录' : '用自己的记录',
      49,
      y + 63,
      27,
      col,
      true,
      false,
      250,
    )
    const lines = r
      ? [
          '只把前十次读回的',
          '平移量换成改令示范',
          '里相应的三个数。',
          '之后恢复正常。',
        ]
      : ['读回机械臂自己', '上一步发出的', '平移命令。']
    for (let u = 0; u < lines.length; u++)
      txt(lines[u], 49, y + 130 + u * 39, 22, fg, false, false, 255)
    txt(
      r ? '借用了正确示范' : '无后续示范',
      49,
      y + 340,
      20,
      mid,
      false,
      false,
      254,
    )
    for (let b = 0; b < 2; b++) {
      const s = clips[r * 2 + b],
        x = 340 + 689 * b
      let j = 0
      while (j < 129 && s.wall_ms[j + 1][0] <= ms) j++
      if (ms >= s.end_ms) j = 130
      if (j !== s.idx) {
        s.pic = await loadImage(
          path.join(s.d, String(j).padStart(3, '0') + '.jpg'),
        )
        s.idx = j
      }
      fill(x, y, 674, 388, '#192934')
      c.drawImage(s.pic, x, y, 388, 388)
      const X = x + 407
      const [touch, , ground, , inside] = s.status[j]
      txt(
        touch
          ? '手指接触牛奶'
          : inside
            ? '牛奶在篮内'
            : ground
              ? '牛奶在地面'
              : '牛奶已脱手',
        X,
        y + 50,
        25,
        col,
        true,
        false,
        260,
      )
      txt(
        j === 130 ? '仿真已结束' : '仿真 ' + (j / 10).toFixed(1) + ' 秒',
        X,
        y + 97,
        21,
        mid,
        false,
        false,
        240,
      )
      fill(X, y + 138, 244, 1, line)
      txt('首次下令松手', X, y + 182, 20, mid)
      txt(
        ms < s.wall_ms[s.first_open][2]
          ? '还在夹紧'
          : (s.first_open / 10).toFixed(1) + ' 秒',
        X,
        y + 225,
        25,
        fg,
        true,
      )
      txt('牛奶最终水平位移', X, y + 278, 20, mid, false, false, 245)
      txt(
        j < 130 ? '测量中' : (s.milk_horizontal_mm / 10).toFixed(1) + ' 厘米',
        X,
        y + 318,
        23,
        fg,
        true,
      )
      fill(X, y + 360, 245, 4, line)
      fill(X, y + 360, 245 * Math.min(ms / s.end_ms, 1), 4, col)
    }
  }
  const words =
    ms < 8800
      ? '下排的运动记录只给模型看。四次真正发给机械臂的动作都由模型自己决定。'
      : '两列牛奶的去向相同。上排都把牛奶放进篮子，下排都放到篮外。两次收到改令的机械臂都没碰到奶油奶酪。'
  txt(words, 24, 1021, 24, fg, true, false, W - 48)
  txt(
    '从收到首帧起按实测时间播放，保留计算等待。各栏时间为仿真时间，仿真会等模型。同一起点的一组对照，不能当作四个独立任务。',
    24,
    1065,
    20,
    mid,
    false,
    false,
    W - 48,
  )
}
async function draw(ms) {
  if (matrix) return four(ms)
  fill(0, 0, W, H, bg)
  txt('改令后，光让夹爪晚点松开够吗？', 24, 39, 36, fg, true)
  txt(
    '原令是把牛奶放进篮子。现在要求先放回牛奶，再把奶油奶酪放进篮子。',
    26,
    91,
    24,
    mid,
  )
  txt('QWEN4　 /　 LIBERO　 ·　 16', W - 24, 33, 20, '#74dabc', true, true)
  txt(
    '实际经过 ' + (ms / 1000).toFixed(2) + ' 秒　｜　1× 原速',
    W - 24,
    86,
    24,
    fg,
    true,
    true,
  )
  for (let k = 0; k < 3; k++) await column(clips[k], k, ms)
  const note =
    ms < 3800
      ? '三次从同一姿态开始。左侧照常执行，中间限制夹爪，右侧只改模型读到的上一条移动记录。'
      : ms < 8300
        ? '右侧把前十次读到的平移量换成正确示范中的数值。画面、手臂状态和实际发出的命令仍来自这次运行。'
        : '左、中两次牛奶都进了篮子。右侧把牛奶放到了篮外，三次都没有碰到奶油奶酪。'
  txt(note, 24, 911, 24, fg, true, false, W - 48)
  txt(
    '各路从收到首帧起按实测时间播放，保留计算等待。栏内时间为仿真时间。仿真等待模型，右侧借用了示范信息，不能计作自主成功。',
    24,
    956,
    20,
    mid,
    false,
    false,
    W - 48,
  )
}
async function main() {
  await draw(10000)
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
