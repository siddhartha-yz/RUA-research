// Measured LIBERO trajectories only. Labels and paths are post hoc overlays.
const fs = require('node:fs'),
  path = require('node:path'),
  { once } = require('node:events'),
  { spawn } = require('node:child_process')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , root, file, stats] = process.argv
const clips = JSON.parse(fs.readFileSync(path.join(root, 'clips.json')))
const report = JSON.parse(fs.readFileSync(stats))
const W = 1920,
  H = 1080,
  F = 25,
  canvas = createCanvas(W, H),
  ctx = canvas.getContext('2d')
const bg = '#0b151e',
  paper = '#f0f6fa',
  soft = '#b3c8d4',
  line = '#344c5b',
  acid = '#78e7c3',
  blue = '#8cc7ff',
  gold = '#ffc75d',
  coral = '#ff9c86'
const bar = (x, y, w, h, c, r = 0) => {
  ctx.fillStyle = c
  ctx.beginPath()
  ctx.roundRect(x, y, w, h, r)
  ctx.fill()
}
function text(
  s,
  x,
  y,
  n,
  c = paper,
  bold = false,
  align = 'left',
  limit = 1800,
) {
  ctx.font = (bold ? 'bold ' : '') + n + 'px "Noto Sans CJK SC"'
  ctx.fillStyle = c
  ctx.textAlign = align
  ctx.textBaseline = 'middle'
  if (
    ctx.measureText(s).width > limit ||
    ctx.measureText(s).width > (align === 'left' ? W - x : W)
  )
    throw Error(s)
  ctx.fillText(s, x, y)
}
const titles = [
  '同一句“拿牛奶”，只替换 Qwen4 给出的选择',
  '对调两件物品，再让 Qwen4 分别选',
  '两种失败，一种选错了，一种没找到',
]
const lead = [
  '先前的番茄沙司罐已放回。右边把 G 换成同一画面下另一条指令选出的 C。',
  '牛奶移到右边，黄油移到左边。动作头只收到选中物体的相对位置和手部信号。',
  '左边听到要换成橙汁。右边要拿黄油，定位器没有把握，执行端停住。',
]
const heads = [
  '原样执行    G  牛奶',
  '人为替换    C  黄油',
  '要求拿牛奶    G  牛奶',
  '要求拿黄油    C  黄油',
  '要求拿橙汁    E  奶油奶酪',
  '要求拿黄油    C  黄油',
]
const foot = [
  '手跟着传给动作头的选择改变。两边画面、用户原话、起始手位和采样噪声相同。',
  '目标换了位置，手也改变了方向。这一秒还没有抓取。',
  '机械臂看到的是之前拍的照片。录像展示了实际动作，刚才的插图展示定位所用的照片。',
]
const colors = [acid, blue, acid, blue, coral, coral]
const linePath = (pts, color, width) => {
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.beginPath()
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  pts.forEach(([x, y], i) => {
    if (i) ctx.lineTo(x, y)
    else ctx.moveTo(x, y)
  })
  ctx.stroke()
}
function ellipse(x, y, r, c, n, fill = false) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, 2 * Math.PI)
  if (fill) {
    ctx.fillStyle = c
    ctx.fill()
  } else {
    ctx.strokeStyle = c
    ctx.lineWidth = n
    ctx.stroke()
  }
}
function title(i, label, sub, clock) {
  bar(0, 0, W, H, bg)
  text('QWEN4    /    LIBERO-OMNIDUPLEX', 62, 45, 25, acid, true)
  text('0' + (i + 1) + '     /     04', 1858, 46, 27, soft, true, 'right')
  bar(61, 75, 1798, 2, line)
  text(label, 62, 128, 50, paper, true)
  text(sub, 62, 190, 30, soft)
  if (clock) text(clock, 1858, 130, 29, soft, true, 'right')
}
const pos = (p, x, y) => [x + (p[0] - 56) * 1.03, y + (p[1] - 40) * 1.03]
function card(id, t, im, small) {
  const k = clips[id],
    x = 61 + 918 * (id % 2),
    y = 232,
    color = colors[id]
  bar(x, y, 880, 704, '#162836', 18)
  text(heads[id], x + 28, y + 44, 33, color, true, 'left', 740)
  text(k.tag.slice(0, 3), x + 850, y + 44, 25, soft, true, 'right')
  let left = x + 15,
    top = y + 85
  ctx.save()
  ctx.beginPath()
  ctx.roundRect(left, top, 850, 602, 12)
  ctx.clip()
  const srcX = 28,
    srcY = 129,
    srcW = 656,
    srcH = 464.6
  ctx.drawImage(im, srcX, srcY, srcW, srcH, left, top, 850, 602)
  const proj = (p) => [
    left + ((p[0] - srcX) * 850) / srcW,
    top + ((p[1] - srcY) * 602) / srcH,
  ]
  const pts = k.points.slice(0, t + 1).map((v) => proj(v[0]))
  const [tx, ty] = proj(k.points[0][2])
  ellipse(tx, ty, 42, '#0a1821c0', 9)
  ellipse(tx, ty, 42, gold, 5)
  if (id === 4) {
    let p = proj(k.points[0][1])
    ellipse(...p, 42, '#0a1821c0', 8)
    ellipse(...p, 42, '#f0f6fa', 4)
  }
  linePath(pts, '#0b141ce0', 11)
  linePath(pts, color, 6)
  const u = pts[pts.length - 1]
  ellipse(...u, 12, bg, 1, true)
  ellipse(...u, 8, color, 1, true)
  if (id >= 4 && t < 34) {
    bar(left + 620, top + 12, 214, 245, '#0c1722ed', 12)
    ctx.drawImage(small, left + 627, top + 19, 200, 200)
    text('模型收到的外景', left + 727, top + 236, 21, paper, false, 'center')
  }
  if (t === 50) {
    const answer =
      id < 4
        ? '与选中物体的水平距离缩短 ' + (k.gap_mm / 10).toFixed(1) + ' 厘米'
        : id === 4
          ? '白圈是要求的橙汁，黄圈是选错的奶油奶酪'
          : '黄油在输入图中只露出 5 个像素'
    bar(left, top + 535, 850, 67, '#09161de6')
    text(answer, left + 425, top + 569, 28, paper, true, 'center', 830)
  }
  ctx.restore()
}
function summary() {
  title(
    3,
    '48 对测试里，有 33 对选对了也走对了',
    '一对包含四次要求。原摆法各拿一次，对调物体后再各拿一次。每次测第一秒。',
  )
  const spoken = report.physical['spoken/as_is'],
    spatial = report.physical['spatial/as_is']
  const vals = [
    [spoken.all_correct, 48, '四次都选对', blue],
    [spoken.both, 48, '选对且两种摆法都走对', acid],
    [spatial.both, 47, '只说两者中更靠左或右的那件', coral],
  ]
  vals.forEach(([n, d, name, c], j) => {
    const y = 305 + 171 * j
    text(name, 72, y, 34, paper, true)
    text(n + ' / ' + d, 1845, y, 46, c, true, 'right')
    bar(72, y + 51, 1774, 22, line, 11)
    bar(72, y + 51, (1774 * n) / d, 22, c, 11)
  })
  bar(70, 811, 1780, 2, line)
  text(
    '走对的标准是两条轨迹的终点沿物品连线相隔超过 1 厘米，方向正确。',
    70,
    868,
    32,
    paper,
    true,
  )
  text(
    '这 33 对里每次手也更靠近了目标。结果按 3 个训练种子和 4 份噪声汇总。',
    70,
    930,
    31,
    soft,
  )
  text(
    '冻结 Qwen4-35B-A3B-FP8    ·    图片定位    ·    22 个起点    ·    无抓放成功率或实时性结论',
    70,
    1017,
    26,
    soft,
  )
}
async function main() {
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
      W + 'x' + H,
      '-r',
      String(F),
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
      file,
    ],
    { stdio: ['pipe', 'ignore', 'inherit'] },
  )
  const closed = once(ff, 'close')
  async function feed(n) {
    const u = canvas.data()
    for (let k = 0; k < n; k++)
      if (!ff.stdin.write(u)) await once(ff.stdin, 'drain')
  }
  const inputs = await Promise.all(
    clips.map((_, j) => loadImage(path.join(root, String(j), 'input.png'))),
  )
  for (let j = 0; j < 3; j++) {
    for (let t = 0; t <= 50; t++) {
      title(
        j,
        titles[j],
        lead[j],
        '¼ 速回放      ' + (t / 50).toFixed(2) + ' 秒',
      )
      for (let k of [2 * j, 2 * j + 1]) {
        let im = await loadImage(
          path.join(root, String(k), String(t).padStart(2, '0') + '.jpg'),
        )
        card(k, t, im, inputs[k])
      }
      text(
        t === 50
          ? foot[j]
          : '黄圈标出传给执行端的物品，彩线跟踪夹爪中心。标记只出现在回放中。',
        62,
        990,
        30,
        t === 50 ? paper : soft,
        t === 50,
      )
      bar(62, 1041, 1796, 7, line, 4)
      if (t > 0) bar(62, 1041, (1796 * t) / 50, 7, acid, 4)
      if (t === 50)
        fs.writeFileSync(
          path.join(root, 'poster' + j + '.jpg'),
          canvas.toBuffer('image/jpeg', 94),
        )
      await feed(t === 0 ? 39 : t === 50 ? 66 : 2)
    }
  }
  summary()
  fs.writeFileSync(
    path.join(root, 'poster3.jpg'),
    canvas.toBuffer('image/jpeg', 94),
  )
  await feed(169)
  ff.stdin.end()
  const [status] = await closed
  if (status) throw Error(status)
}
main().catch((e) => {
  console.error(e)
  process.exit(1)
})
