// node location_movie.cjs RENDER_FOLDER MOVIE.mp4 PREVIEW.jpg location_results.json [--position]
// Requires @napi-rs/canvas, ffmpeg, and Noto Sans CJK SC.
const fs = require('node:fs')
const path = require('node:path')
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , root, movie, poster, scores] = process.argv
const clips = JSON.parse(fs.readFileSync(path.join(root, 'clips.json')))
const results = JSON.parse(fs.readFileSync(scores)).heldout
const focus = process.argv.includes('--position')
const W = 1920,
  H = 1080,
  fps = 25
const canvas = createCanvas(W, H),
  c = canvas.getContext('2d')
const bg = '#0e1721',
  paper = '#f4f7fa',
  pale = '#bdcbd9',
  line = '#31465a',
  panel = '#172634'
const hues = ['#8bc5ff', '#64e2bb', '#dcadff'],
  yellow = '#ffcf63'
function text(
  s,
  x,
  y,
  n,
  color = paper,
  bold = false,
  align = 'left',
  limit = 1910,
) {
  c.fillStyle = color
  c.font = (bold ? 'bold ' : '') + n + 'px "Noto Sans CJK SC"'
  c.textAlign = align
  c.textBaseline = 'middle'
  if (c.measureText(s).width > limit + 2)
    throw Error('Text too wide: ' + s + ' ' + c.measureText(s).width)
  c.fillText(s, x, y)
}
function box(x, y, w, h, fill, r = 0) {
  c.fillStyle = fill
  c.beginPath()
  c.roundRect(x, y, w, h, r)
  c.fill()
}
function dot(x, y, r, fill) {
  c.fillStyle = fill
  c.beginPath()
  c.arc(x, y, r, 0, 2 * Math.PI)
  c.fill()
}
function ring(x, y, r, color, w) {
  c.strokeStyle = color
  c.lineWidth = w
  c.beginPath()
  c.arc(x, y, r, 0, Math.PI * 2)
  c.stroke()
}
function stroke(pts, color, w) {
  c.strokeStyle = color
  c.lineWidth = w
  c.lineCap = 'round'
  c.lineJoin = 'round'
  c.beginPath()
  pts.forEach(([x, y], j) => (j ? c.lineTo(x, y) : c.moveTo(x, y)))
  c.stroke()
}
function header(k, title, time) {
  box(0, 0, W, H, bg)
  text(
    'Qwen4   /   LIBERO    ·    放回第一件后，接下来的一秒',
    66,
    54,
    30,
    hues[1],
    true,
  )
  text(time, 1854, 54, 30, pale, false, 'right', 842)
  text(title, 64, 132, 54, paper, true, 'left', 1620)
  text('0' + (k + 1) + '   /   04', 1854, 132, 31, pale, true, 'right')
}
const titles = [
  '原来的摆法，要求拿橙汁',
  '把黄油和橙汁对调，要求拿黄油',
  '仍然要求拿黄油，换一个相似的起点',
]
const captions = [
  '右边的手转向橙汁，一秒后近了 5.8 厘米。左边的手反而远了 5.4 厘米。',
  '目标几乎在刚才同一处。给了正确位置，右边的手仍然远了 1.0 厘米。',
  '两边的手都离黄油更远了。位置已经给对，动作仍会受其他输入影响。',
]
function point(clip, i) {
  return i % 5 === 0 ? clip.observed[i / 5] : clip.frames[i].ee
}
function dist(p, q) {
  return Math.hypot(p[0] - q[0], p[1] - q[1]) * 100
}
const shortLabels = ['图文 + 真值', '只给真值', '只给估计']
const note = [
  '只保留正确位置，手靠近橙汁 11.0 厘米。让模型自己估位置，只靠近了 4.8 厘米。',
  '要去的位置没变。中间仍然走对，左边却转向另一侧。黄油被手挡住了大半。',
  '另一个起点，左边反而远了 7.0 厘米。中间近了 10.8 厘米，右边只近了 2.2 厘米。',
]
function compactFrame(clip, index, t, im) {
  const x = 64 + index * 457,
    y = 317,
    side = 437,
    hue = hues[index]
  box(x, 196, side, 732, panel, 18)
  text(
    ['图文和正确位置', '只给正确位置', '只给估计的位置'][index],
    x + 22,
    231,
    32,
    hue,
    true,
    'left',
    402,
  )
  text(
    ['位置来自仿真器', '图文直连已关闭', '从 Qwen4 图文向量估计'][index],
    x + 22,
    281,
    25,
    pale,
    false,
    'left',
    400,
  )
  c.drawImage(im, x, y, side, side)
  const place = clip.frames[t].xy[clip.goal]
  const px = x + (place[0] * side) / 640,
    py = y + (place[1] * side) / 640
  ring(px, py, 27, '#000000aa', 8)
  ring(px, py, 27, yellow, 4)
  stroke(
    [
      [px - 28, py],
      [px - 75, py - 23],
    ],
    '#0a1420b9',
    7,
  )
  stroke(
    [
      [px - 28, py],
      [px - 75, py - 23],
    ],
    yellow,
    3,
  )
  box(px - 154, py - 45, 85, 43, '#0e1721ef', 7)
  text(
    clip.goal ? '橙汁' : '黄油',
    px - 111,
    py - 25,
    24,
    yellow,
    true,
    'center',
  )
  const goal = clip.objects[clip.goal],
    r = dist(point(clip, t), goal),
    diff = dist(point(clip, 0), goal) - r
  text(
    '水平距离 ' + r.toFixed(1) + ' cm',
    x + 22,
    795,
    29,
    pale,
    false,
    'left',
    402,
  )
  text(
    Math.abs(diff) < 0.05
      ? '手的起点'
      : (diff > 0 ? '靠近了 ' : '远离了 ') + Math.abs(diff).toFixed(1) + ' cm',
    x + 22,
    869,
    40,
    Math.abs(diff) < 0.05 ? paper : diff > 0 ? hues[1] : '#ffab92',
    true,
    'left',
    400,
  )
}
function compactMap(pair, t) {
  const x = 1435,
    w = 421,
    base = pair[0].observed[0]
  box(x, 196, w, 732, panel, 18)
  text('手的三条路径', x + 22, 231, 32, paper, true)
  text('俯视图，每格 10 厘米', x + 22, 281, 25, pale)
  function xy(p) {
    return [x + 137 + (p[1] - base[1]) * 940, 562 + (p[0] - base[0]) * 940]
  }
  const origin = xy(base)
  for (let i = -1; i <= 2; i++)
    stroke(
      [
        [origin[0] + 94 * i, 320],
        [origin[0] + 94 * i, 758],
      ],
      line,
      1,
    )
  for (let i = -2; i <= 2; i++)
    stroke(
      [
        [x + 22, origin[1] + 94 * i],
        [x + w - 22, origin[1] + 94 * i],
      ],
      line,
      1,
    )
  stroke([origin, xy(pair[0].objects[pair[0].goal])], '#b89c54', 2)
  for (let j = 0; j < 2; j++) {
    const [a, b] = xy(pair[0].objects[j]),
      hit = j === pair[0].goal
    dot(a, b, 10, hit ? yellow : '#8f9fb0')
    if (hit) ring(a, b, 18, yellow, 3)
    text(
      (hit ? '目标  ' : '') + (j ? '橙汁' : '黄油'),
      a + 26,
      b,
      26,
      hit ? yellow : pale,
      true,
      'left',
      161,
    )
  }
  text('起点', origin[0] - 18, origin[1], 23, pale, false, 'right')
  pair.forEach((clip, j) => {
    const trace = clip.frames.slice(0, t + 1).map((_, i) => xy(point(clip, i)))
    stroke(trace, hues[j], 5)
    dot(...trace.at(-1), 8, hues[j])
    dot(x + 41, 786 + 51 * j, 7, hues[j])
    text(shortLabels[j], x + 62, 786 + 51 * j, 26, hues[j], true)
  })
  dot(...origin, 5, paper)
}
function positionSummary() {
  header(
    3,
    '模型能按坐标伸手，但这次没学会自己找坐标',
    '48 对物品   ·   两种摆法都练过   ·   仿真诊断',
  )
  text(
    '交换前后都要求手往对的方向分开超过 1 厘米。这里只看伸手一秒，没有测抓取。',
    67,
    224,
    34,
    pale,
    false,
    'left',
    1792,
  )
  const modes = ['xy_both', 'xy_hide_context', 'estimate_only']
  ;['图文和正确位置', '只给正确位置', '只给估计的位置'].forEach((label, j) => {
    const y = 346 + j * 140,
      n = results[modes[j]].both_gt0_10_50[1]
    text(label, 67, y, 39, paper, true)
    box(480, y - 19, 1140, 38, line, 8)
    box(480, y - 19, (1140 * n) / 48, 38, hues[j], 8)
    text(n + ' / 48', 1690, y, 39, hues[j], true)
  })
  box(64, 741, 1792, 244, panel, 16)
  text(
    '中间和右边用同一份动作头权重，只改了坐标来源。',
    100,
    802,
    40,
    paper,
    true,
  )
  text(
    '中间由仿真器指定正确位置。右边用 7 个训练起点拟合的小模型从 Qwen4 图文向量估计。',
    100,
    882,
    32,
    pale,
    false,
    'left',
    1727,
  )
  text(
    '右边的定位误差中位数为 14.7 厘米。频繁伸错方向，不能由此判断 Qwen4 听错了物名。',
    100,
    941,
    32,
    pale,
    false,
    'left',
    1727,
  )
  text(
    '三组示例均为选段。所有动作头还会接收手部状态及历史命令。',
    66,
    1029,
    25,
    pale,
  )
}
function panelFrame(clip, index, t, im) {
  const x = 64 + index * 603,
    y = 266,
    side = 575,
    hue = hues[index]
  box(x, 196, side, 740, panel, 18)
  text(
    index ? '给正确的水平相对位置' : '不给额外位置',
    x + 24,
    230,
    34,
    hue,
    true,
    'left',
    528,
  )
  c.drawImage(im, x, y, side, side)
  const place = clip.frames[t].xy[clip.goal]
  const px = x + (place[0] * side) / 640,
    py = y + (place[1] * side) / 640
  ring(px, py, 35, '#000000aa', 8)
  ring(px, py, 35, yellow, 4)
  stroke(
    [
      [px - 37, py],
      [px - 70, py],
      [px - 94, py - 32],
    ],
    '#0a1420b9',
    7,
  )
  stroke(
    [
      [px - 37, py],
      [px - 70, py],
      [px - 94, py - 32],
    ],
    yellow,
    3,
  )
  box(px - 190, py - 55, 99, 47, '#0e1721ef', 8)
  text(
    clip.goal ? '橙汁' : '黄油',
    px - 140,
    py - 33,
    26,
    yellow,
    true,
    'center',
  )
  const goal = clip.objects[clip.goal],
    r = dist(point(clip, t), goal),
    diff = dist(point(clip, 0), goal) - r
  text(
    '距目标 ' + r.toFixed(1) + ' cm',
    x + 20,
    884,
    30,
    paper,
    true,
    'left',
    278,
  )
  text(
    Math.abs(diff) < 0.05
      ? '起点'
      : (diff > 0 ? '近了 ' : '远了 ') + Math.abs(diff).toFixed(1) + ' cm',
    x + side - 20,
    884,
    31,
    Math.abs(diff) < 0.05 ? pale : diff > 0 ? hues[1] : '#ffab92',
    true,
    'right',
    258,
  )
}
function mapView(pair, t) {
  const x = 1270,
    w = 586
  box(x, 196, w, 740, panel, 18)
  text('俯视手的实际路径', x + 28, 230, 34, paper, true)
  const base = pair[0].observed[0]
  function xy(p) {
    return [x + 211 + (p[1] - base[1]) * 1120, 575 + (p[0] - base[0]) * 1120]
  }
  const origin = xy(base)
  for (let i = -1; i <= 3; i++)
    stroke(
      [
        [origin[0] + 112 * i, 282],
        [origin[0] + 112 * i, 804],
      ],
      line,
      1,
    )
  for (let i = -2; i <= 2; i++)
    stroke(
      [
        [x + 29, origin[1] + 112 * i],
        [x + w - 29, origin[1] + 112 * i],
      ],
      line,
      1,
    )
  for (let j = 0; j < 2; j++) {
    const [a, b] = xy(pair[0].objects[j]),
      hit = j === pair[0].goal
    dot(a, b, 11, hit ? yellow : '#8f9fb0')
    if (hit) ring(a, b, 21, yellow, 3)
    text(
      (hit ? '目标  ' : '') + (j ? '橙汁' : '黄油'),
      a + 33,
      b,
      27,
      hit ? yellow : pale,
      true,
      'left',
      197,
    )
  }
  stroke([origin, xy(pair[0].objects[pair[0].goal])], '#b89c54', 2)
  text('手的起点', origin[0] - 24, origin[1], 25, pale, false, 'right')
  pair.forEach((clip, j) => {
    const trace = clip.frames.slice(0, t + 1).map((_, i) => xy(point(clip, i)))
    stroke(trace, hues[j], 6)
    dot(...trace.at(-1), 10, hues[j])
  })
  dot(...origin, 6, paper)
  stroke(
    [
      [x + 42, 796],
      [x + 154, 796],
    ],
    pale,
    3,
  )
  text('10 cm', x + 98, 769, 23, pale, false, 'center')
  dot(x + 56, 856, 8, hues[0])
  text('不给位置', x + 77, 856, 27, hues[0], true)
  dot(x + 266, 856, 8, hues[1])
  text('给正确相对位置', x + 287, 856, 27, hues[1], true)
  text('按水平距离计算，不含高度变化', x + 38, 901, 25, pale)
}
function summary() {
  header(
    3,
    '给出目标位置后，两种摆法一起练更有效',
    '22 个留出起点   ·   48 对物品   ·   仿真诊断',
  )
  text(
    '每对物品交换前后都要伸对方向，两条路线沿物品连线的间距都要超过 1 厘米。',
    67,
    220,
    34,
    pale,
  )
  const labels = ['不给位置', '给水平方向', '给两轴偏移量']
  for (let j = 0; j < 3; j++) {
    const y = 314 + j * 156
    text(labels[j], 67, y + 29, 39, paper, true)
    ;['one', 'both'].forEach((condition, k) => {
      const tag = ['blank', 'axis', 'xy'][j] + '_' + condition
      const n = results[tag].both_gt0_10_50[1],
        a = y + 56 * k
      text(k ? '两种摆法' : '只练原位', 492, a, 30, hues[k], true, 'right')
      box(520, a - 14, 1120, 28, line, 8)
      box(520, a - 14, (1120 * n) / 48, 28, hues[k], 8)
      text(n + ' / 48', 1685, a, 34, hues[k], true)
    })
  }
  box(62, 774, 1796, 202, panel, 18)
  text(
    '25 对通过方向检查。其中 18 对在四次比较里，手的平均终点都更靠近指定物品。',
    94,
    826,
    36,
    paper,
    true,
    'left',
    1726,
  )
  text(
    '位置由仿真器提供。实验只回放第一秒的伸手动作，没有测抓取、放进篮子或实时响应。',
    94,
    911,
    33,
    pale,
    false,
    'left',
    1726,
  )
  text(
    '同一动作头结构   /   同一批动作   /   每组 3 个训练种子，每个种子 4 份噪声',
    65,
    1028,
    26,
    pale,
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
      '17',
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
    const a = canvas.data()
    for (let i = 0; i < n; i++)
      if (!ff.stdin.write(a)) await once(ff.stdin, 'drain')
  }
  for (let k = 0; k < clips.length; k++) {
    for (let i = 0; i <= 50; i++) {
      header(
        k,
        titles[k],
        '仿真起点 ' +
          (k === 2 ? '023' : '025') +
          '    ·    半速回放    ·    ' +
          (i / 50).toFixed(2) +
          ' 秒',
      )
      for (let j = 0; j < (focus ? 3 : 2); j++) {
        const col = focus ? j + 1 : j
        const im = await loadImage(
          path.join(root, k + '_' + col, String(i).padStart(2, '0') + '.jpg'),
        )
        ;(focus ? compactFrame : panelFrame)(clips[k][col], j, i, im)
      }
      if (focus) compactMap(clips[k].slice(1), i)
      else mapView(clips[k].slice(0, 2), i)
      if (i < 50) {
        text(
          focus
            ? '黄圈是指定物体。中间和右边用同一套动作头，只改变目标位置从哪儿来。'
            : '黄色圈标出目标。两组都练过两种摆法，右边额外收到仿真器给的正确位置。',
          65,
          1003,
          33,
          pale,
          false,
          'left',
          1793,
        )
      } else {
        text(
          (focus ? note : captions)[k],
          65,
          1003,
          35,
          paper,
          true,
          'left',
          1793,
        )
        if (k === 0) fs.writeFileSync(poster, canvas.toBuffer('image/jpeg', 93))
      }
      box(65, 1051, 1790, 6, line, 3)
      if (i > 0) box(65, 1051, (1790 * i) / 50, 6, hues[1], 3)
      await feed(i === 0 ? 27 : i === 50 ? 66 : 1)
    }
  }
  if (focus) positionSummary()
  else summary()
  await feed(153)
  ff.stdin.end()
  const [status] = await closed
  if (status !== 0) throw Error('ffmpeg status ' + status)
}
main().catch((err) => {
  console.error(err)
  process.exit(1)
})
