// node grip_examples.cjs EXAMPLES_DIRECTORY MP4_FILE POSTER_JPG
// Replay by arrival time, not by simulation time. No smoothing or time compression.
const fs = require('node:fs'),
  path = require('node:path')
const { once } = require('node:events'),
  { spawn } = require('node:child_process')
const assert = require('node:assert/strict')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , dir, video, poster] = process.argv
const clips = JSON.parse(fs.readFileSync(path.join(dir, 'index.json'), 'utf8'))
assert.deepEqual(
  clips.map((x) => x.outcome),
  ['in', 'out', 'in', 'out', 'in', 'out', 'in', 'in'],
)
const phrases = process.argv.includes('--phrases')
const roles = phrases
  ? ['牛奶　①', '黄油', '番茄酱', '牛奶　②']
  : ['布丁　①', '布丁　②', '牛奶　①', '牛奶　②']
const ids = phrases
  ? ['022', '027', '010', '023']
  : ['012', '017', '013', '021']
assert.deepEqual(
  clips.map((x) => x.name),
  ids.flatMap((id) => [id + '_0', id + '_1']),
)
const cats = {
  hold: '还接触夹爪',
  in: '在篮子里',
  out: '篮外触地',
  air: '已脱手',
}
const W = 1920,
  H = 1248,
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
async function draw(ms) {
  rect(0, 0, W, H, '#0d1d27')
  text(
    phrases
      ? '同样要求放到地面，换个说法会改变动作吗？'
      : '只改一句话，手里的物体能离开篮子吗？',
    32,
    42,
    38,
    white,
    true,
  )
  text(
    phrases
      ? '上排　Put the item currently in your gripper on the floor outside the basket.　　 下排　clear spot on the floor instead.'
      : '每列从同一状态出发。上排按原令放进篮子，下排临时改为放到地面。没有改动模型读回的命令。',
    32,
    94,
    25,
    dim,
  )
  text(
    '从收到第一帧起　' + (ms / 1000).toFixed(2) + ' 秒　 ·　 1× 原速',
    W - 34,
    43,
    25,
    white,
    true,
    'right',
  )
  text('QWEN4　/　LIBERO-OBJECT', W - 34, 94, 21, green, true, 'right')
  for (let m = 0; m < clips.length; m++) {
    const v = clips[m],
      col = m >> 1,
      row = m % 2
    const x = 31 + col * 470,
      y = 183 + row * 461
    if (!row) {
      text(roles[col], x, 151, 25, white, true)
      text(
        phrases
          ? col === 3
            ? '两次都进篮'
            : '短句送到篮外'
          : col === 3
            ? '反例'
            : '实际改到篮外',
        x + 444,
        151,
        21,
        col === 3 ? orange : green,
        true,
        'right',
      )
    }
    let i = v.times.findLastIndex((s) => s <= ms)
    assert(i >= 0 && i <= 60)
    if (v.i !== i) {
      v.frame = await loadImage(
        path.join(dir, v.name, String(i).padStart(3, '0') + '.jpg'),
      )
      v.i = i
    }
    c.drawImage(v.frame, x, y, 448, 448)
    const accent = row ? (col === 3 ? orange : green) : blue
    rect(x, y, 448, 4, accent)
    rect(x, y + 4, 448, 43, '#091b25db')
    text(
      phrases
        ? row
          ? '地面空处'
          : '篮外地面'
        : row
          ? '改成放地面'
          : '原令放进篮',
      x + 14,
      y + 25,
      21,
      accent,
      true,
    )
    text(
      '仿真 ' + (i / 10).toFixed(1) + ' 秒',
      x + 432,
      y + 25,
      20,
      white,
      false,
      'right',
    )
    rect(x, y + 401, 448, 47, '#06141ceb')
    text(cats[v.state[i]], x + 14, y + 424, 21, accent, true)
    text(
      ms < v.open_ms
        ? '尚未下令张开'
        : '首次下令张开 ' + (v.open_ms / 1000).toFixed(2) + ' 秒',
      x + 432,
      y + 424,
      19,
      white,
      false,
      'right',
      280,
    )
  }
  rect(31, 1120, W - 62, 3, '#2d434c')
  rect(31, 1120, (W - 62) * Math.min(ms / total, 1), 3, green)
  text(
    phrases
      ? ms < 3700
        ? '上下两排起点、原令、模型、随机数相同。只换第二句，两次都要求放在地面，未指定另外一件物体。'
        : ms < 7900
          ? '前三列下排松手更晚，右边的牛奶两种说法都进了篮。这四列是选出的例子。'
          : '全部 23 组中，上排 1 次落在篮外地面，下排 15 次。有 14 组从篮内转到篮外，没有相反变化。'
      : ms < 3800
        ? '前 3 列是 23 组改令测试里，物体稳定落在篮外地面的全部例子。右边是另一个没有做到的起点。'
        : ms < 8300
          ? '最右两列收到完全相同的第二句话 “clear spot on the floor instead.”。两列的起点、原令和采样噪声不同。'
          : '23 次真实改令中，19 次仍进篮、3 次在篮外地面、1 次未定。三次改到篮外都只换了放置位置。',
    31,
    1163,
    25,
    white,
    true,
  )
  text(
    '各段按收到相机画面的实际时刻对齐播放，保留推理等待。首次张开标的是实际发令时间。仿真器等模型计算，仿真 6 秒末只检查原物体的落点。',
    31,
    1211,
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
