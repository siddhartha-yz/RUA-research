// Compare the archived baseline and wall-clock robot with a common physics time axis.
const fs = require('node:fs'),
  path = require('node:path')
const { loadImage } = require('@napi-rs/canvas')
const [, , dir, movie, scoreFile] = process.argv
const score = JSON.parse(fs.readFileSync(scoreFile))
const {
  encoder,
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
} = require('./film_tools.cjs')
const groups = ['030', '011']
function drawPanel(meta, im, side, j) {
  const x = 60 + 918 * side,
    y = 225,
    c = side ? mint : coral
  box(x, y, 880, 634, panel, 20)
  text(
    side
      ? '现在  ·  Qwen4 选操作，动作头控制手'
      : '此前  ·  图文向量直接进动作头',
    x + 25,
    y + 40,
    32,
    c,
    true,
  )
  text(
    side ? '计入等待' : '仿真等待模型',
    x + 854,
    y + 40,
    24,
    gray,
    false,
    'right',
  )
  const left = x + 12,
    top = y + 79,
    w = 856,
    h = 541
  ctx.save()
  ctx.beginPath()
  ctx.roundRect(left, top, w, h, 10)
  ctx.clip()
  ctx.drawImage(im, 8, 154, 844, 533.5, left, top, w, h)
  const ps = meta.points[j]
  for (let a = 0; a < 2; a++) {
    const cx = left + ((ps[a][0] - 8) * w) / 844,
      cy = top + ((ps[a][1] - 154) * h) / 533.5
    const color = a ? mint : gold
    const rad = j < 12 || j >= 310 ? 42 : 34
    circle(cx, cy, rad, '#11202cba', 7)
    circle(cx, cy, rad, color, 3.6)
    if (j < 7 || j >= 342) {
      const name = names[a ? meta.goal : meta.first]
      let n = name.length * 24 + 24
      let px = Math.max(left + 3, Math.min(left + w - 3 - n, cx - n * 0.5))
      const py = a ? cy - rad - 42 : cy + rad + 6
      box(px, py, n, 36, ink, 6)
      text(name, px + n / 2, py + 17, 23, color, true, 'center')
    }
  }
  if (j >= 345) {
    const label = side
      ? '原物距原位 ' +
        (meta.gap_mm / 10).toFixed(1) +
        ' 厘米，' +
        names[meta.goal] +
        '已入篮'
      : '原物进了篮子，换物失败'
    box(left, top + h - 60, w, 60, '#0b1823f3')
    text(label, left + w / 2, top + h - 30, 29, c, true, 'center', 820)
  }
  ctx.restore()
}
async function film() {
  const { ff, closed, feed } = encoder(movie)
  for (let k = 0; k < groups.length; k++) {
    const base = path.join(dir, groups[k]),
      paths = ['old', 'go'].map((v) => path.join(base, v))
    const meta = paths.map((d) =>
      JSON.parse(fs.readFileSync(path.join(d, 'info.json'))),
    )
    if (
      meta[0].score.join() !== 'in,out' ||
      meta[1].score.join() !== 'out,in' ||
      !meta[1].clock
    )
      throw Error('Check outcomes')
    const { first, goal, decisions } = meta[1]
    for (let j = 0; j <= 350; j++) {
      const sec = j / 25
      header(
        '改口后，把' + names[first] + '放回去，换' + names[goal] + '进篮子',
        '两边从同一状态出发，按仿真时间对齐。黄色圈出原物，绿色圈出新目标。标记在回放时添加。',
        '起点 ' + groups[k] + '    /    ' + (k + 1) + '  ·  3',
        sec.toFixed(2) + ' 秒   /   14.00 秒',
      )
      for (let s = 0; s < 2; s++) {
        const im = await loadImage(
          path.join(paths[s], String(j).padStart(3, '0') + '.jpg'),
        )
        drawPanel(meta[s], im, s, j)
      }
      text('右侧的三次选择', 62, 912, 29, paper, true)
      decisions.forEach(({ at, used, code, ms }, i) => {
        const x = 327 + i * 517
        const a = sec >= at / 10,
          b = sec >= used / 10
        const hue = b ? mint : a ? gold : gray
        circle(x, 909, 7, hue)
        text(
          b ? words[code] : a ? 'Qwen4 计算中' : '等待上一步完成',
          x + 19,
          912,
          29,
          hue,
          b,
          'left',
          463,
        )
        text(
          b
            ? '第 ' +
                (used * 0.1).toFixed(1) +
                ' 秒采用，调用耗时 ' +
                Math.round(ms) +
                ' ms'
            : a
              ? '夹爪保持当前状态'
              : '',
          x + 19,
          964,
          24,
          gray,
        )
      })
      box(60, 1017, 1798, 8, line, 4)
      if (sec > 0) box(60, 1017, (sec / 14) * 1798, 8, mint, 4)
      for (let r of decisions) circle(60 + (1798 * r.at) / 140, 1021, 7, gold)
      if (j === 350)
        fs.writeFileSync(
          path.join(base, 'poster.jpg'),
          canvas.toBuffer('image/jpeg', 94),
        )
      await feed(j === 0 ? 29 : j === 350 ? 47 : 1)
    }
  }
  header(
    '手里已经拿着东西，临时改口后能不能换对？',
    '沿用此前 13 个起点。放回的物品必须脱手且稳定，距离原位不超过 5 厘米，新物品必须稳定入篮。',
    '测量范围    /    3  ·  3',
    '整段 14 秒',
  )
  const entries = [
    ['改口，按真实时间运行', score.go.success, score.go.n],
    ['没改口，继续原任务', score.keep.success, score.keep.n],
  ]
  for (const [i, [name, n, d]] of entries.entries()) {
    const y = 304 + i * 138
    text(name, 78, y, 36, paper, true)
    text(n + ' / ' + d, 1840, y, 54, mint, true, 'right')
    box(78, y + 51, 1764, 18, line, 8)
    box(78, y + 51, (1764 * n) / d, 18, mint, 8)
  }
  text(
    'Qwen4 冻结，用一个字母选当前操作。相机定位已知物品，执行端用相对位置控制手。',
    78,
    602,
    34,
    paper,
    true,
  )
  text(
    '改口时模型调用中位数 ' +
      Math.round(score.go.first_ms[0]) +
      ' ms，第一条采用该决定的命令在中位 ' +
      Math.round(score.go.first_use_ms[0]) +
      ' ms 发出。',
    78,
    684,
    33,
    gray,
  )
  text(
    '每 100 ms 发送一次动作。模型计算期间暂时稳住手，仿真时间继续走。',
    78,
    754,
    32,
    gray,
  )
  box(78, 832, 1764, 2, line)
  text(
    '系统还新增了抓取手位记忆、定位器和对准控制。单独更换语言模型接口能贡献多少，仍待分离。',
    78,
    910,
    29,
    gray,
  )
  text(
    'LIBERO-Object    ·    仿真    ·    第一件已抓住    ·    10 种已知物品    ·    重复诊断起点',
    78,
    1000,
    26,
    mint,
    true,
  )
  fs.writeFileSync(
    path.join(dir, 'summary.jpg'),
    canvas.toBuffer('image/jpeg', 94),
  )
  await feed(189)
  ff.stdin.end()
  const [status] = await closed
  if (status) throw Error(status)
}
film().catch((err) => {
  console.error(err)
  process.exit(1)
})
