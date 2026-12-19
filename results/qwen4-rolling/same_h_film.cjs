// node same_h_film.cjs FRAME_ROOT INPUTS DIAGNOSTIC_ROWS OBJECT_EVENTS MOVIE POSTER
// Inputs are already rendered simulation frames. There is no interpolation.
const fs = require('node:fs'),
  path = require('node:path'),
  assert = require('node:assert/strict')
const { spawn } = require('node:child_process'),
  { once } = require('node:events')
const { createCanvas, loadImage, GlobalFonts } = require('@napi-rs/canvas')
const [, , root, photos, rows, events, movie, poster] = process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR || '/usr/share/fonts/opentype/noto')
const read = (f) => JSON.parse(fs.readFileSync(f, 'utf8'))
const D = read(rows),
  sampled = D.milk.filter((f) => 'answer' in f)
const test = D.episodes.find((q) => q.index === 16)
assert.deepEqual(test.answer, [0, 1])
assert.equal(D.milk.length, 130)
assert.deepEqual(
  sampled.map((x) => x.j),
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 60, 80, 100, 120, 129],
)
assert(sampled.every((f) => f.answer === 1))
const live = !!D.control && !process.argv.includes('--sampled')
if (live) {
  assert.equal(D.control.actions_exact, 130)
  assert.equal(D.control.sim_states_exact, 651)
  assert.equal(D.control.digests_exact, 130)
  assert(D.milk.every((f) => f.live_answer === 1 && f.before_response))
}
const raw = {
  198: '换行',
  271: '两次换行',
  248044: '文本结束',
  248045: '消息开始',
  248046: '消息结束',
  248068: '思考开始标记',
}
const W = 1704,
  H = 1040,
  can = createCanvas(W, H),
  ctx = can.getContext('2d')
const navy = '#10232d',
  panel = '#1a3541',
  light = '#f2f8f7',
  grey = '#b3cdd4',
  orange = '#ffc18e',
  teal = '#70e4c1',
  blue = '#a7d9ff'
const runs = ['now', 'replay'].map((name, i) => {
  const source = path.join(root, name)
  const info = read(path.join(source, 'info.json'))
  const result = read(events).find((r) => r.name === name && r.index === 16)
  assert.equal(info.length, 326)
  assert.equal(result.old, !i)
  assert.equal(result.new, !!i)
  assert.equal(result.old_last_hand_ms, i ? 4180 : 680)
  assert.equal(result.first_hand_ms, i ? 7900 : null)
  return { info, source }
})
function rect(x, y, w, h, c) {
  ctx.fillStyle = c
  ctx.fillRect(x, y, w, h)
}
function text(s, x, y, px, c = light, bold = false, align = 'left', max = W - 80) {
  ctx.font = (bold ? '700 ' : '500 ') + px + 'px "Noto Sans CJK SC","Noto Sans CJK JP","DejaVu Sans"'
  ctx.textBaseline = 'middle'
  ctx.textAlign = align
  ctx.fillStyle = c
  assert(ctx.measureText(s).width <= max + 1, s)
  ctx.fillText(s, x, y)
}
function dot(x, y, r, c) {
  ctx.fillStyle = c
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  ctx.fill()
}
function highlight(x, y) {
  ctx.lineWidth = 4
  ctx.strokeStyle = teal
  ctx.beginPath()
  ctx.arc(x, y, 31, 0, Math.PI * 2)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x, y + 31)
  ctx.lineTo(x, y + 66)
  ctx.stroke()
  rect(x - 84, y + 65, 168, 46, navy)
  text('奶油奶酪', x, y + 88, 24, teal, true, 'center')
}
function draw(j, ims, pic, phase) {
  const t = j * 40,
    tick = Math.min(129, Math.floor(t / 100))
  const current = D.milk[tick],
    seen = sampled.filter((x) => x.j <= tick),
    last = seen.at(-1)
  const intro = phase === 'intro',
    end = phase === 'end',
    hold = phase === 'contact'
  rect(0, 0, W, H, navy)
  text('QWEN4    /    LIBERO     ·     第 16 号    /    同一份图文输入', 40, 37, 22, grey, true)
  text(
    (intro ? '改令到达   ·   定格' : end ? '终点定格' : hold ? '最后接触牛奶   ·   定格' : '仿真时间') +
      '      ' +
      (t / 1000).toFixed(2) +
      '  /  13.00 s',
    1664,
    38,
    23,
    light,
    true,
    'right',
  )
  text('把牛奶放回去，改把奶油奶酪放进篮子', 40, 99, 43, light, true)
  text('原任务　把牛奶放进篮子', 1664, 101, 26, grey, false, 'right')
  rect(40, 149, 1624, 4, '#41616a')
  rect(40, 149, (1624 * t) / 13000, 4, teal)
  for (let i = 0; i < 2; i++) {
    const x = 40 + i * 560,
      v = runs[i].info[j]
    assert.equal(v.ms, t)
    text(i ? '示范重放' : '动作头控制', x, 203, 30, i ? blue : orange, true)
    text(i ? '同样的起点' : '从起点就收到改令', x + 540, 205, 21, grey, false, 'right')
    ctx.drawImage(ims[i], x, 244, 540, 540)
    if (intro) highlight(x + 208, 244 + 332)
    rect(x, 784, 540, 65, panel)
    text(end ? '最终结果' : '夹爪接触', x + 18, 816, 22, grey)
    const word = end
      ? i
        ? '奶油奶酪进篮'
        : '牛奶进篮'
      : v.cream
        ? '奶油奶酪'
        : v.milk
          ? '牛奶'
          : '未接触这两件物体'
    text(
      word,
      x + 520,
      816,
      25,
      end ? (i ? teal : orange) : v.cream ? teal : v.milk ? orange : light,
      true,
      'right',
      320,
    )
  }
  text('语言监测', 1160, 203, 30, teal, true)
  text(live ? '来自左侧同一次前向' : '只在事后读取', 1664, 205, 21, grey, false, 'right')
  rect(1160, 244, 504, 605, panel)
  text('Qwen4 收到的两幅图', 1184, 278, 22, light, true)
  text((tick / 10).toFixed(1) + ' s', 1640, 278, 22, blue, true, 'right')
  ctx.drawImage(pic, 1184, 310, 456, 228)
  text('直接接 LM head', 1184, 579, 22, grey)
  assert(current.j === tick && raw[current.top])
  text(raw[current.top], 1640, 579, 24, light, true, 'right')
  rect(1184, 614, 456, 2, '#33525d')
  text('补上  Target object:  再续写', 1184, 654, 23, grey)
  text('cream cheese', 1184, 709, 33, teal, true)
  text('奶油奶酪', 1640, 708, 24, teal, true, 'right')
  if (live) {
    text('收到画面后，发出动作', 1184, 763, 20, grey)
    text('收到完整的语言回答', 1184, 810, 20, grey)
    text(Math.round(current.command_ms) + ' ms', 1640, 763, 23, orange, true, 'right')
    text(Math.round(current.response_ms) + ' ms', 1640, 810, 23, teal, true, 'right')
  } else {
    text('最近抽查  ' + (last.j / 10).toFixed(1) + ' s', 1184, 767, 21, light)
    text(seen.length + ' / 20 次', 1640, 767, 21, grey, false, 'right')
    for (let k = 0; k < 20; k++) dot(1192 + k * 23, 812, 6, k < seen.length ? teal : '#516974')
  }
  const caption = intro
    ? '起点时夹爪握着牛奶。原令下语言分支答「牛奶」，改令后同一张图上改答「奶油奶酪」。'
    : hold && live
      ? '左侧在 0.68 秒最后接触牛奶。取 0.6 秒的输入，语言端能说出奶油奶酪，命令在回答前已发出。'
      : hold
        ? '0.68 秒是左侧夹爪最后一次碰到牛奶。松手前的 0.6 秒，语言分支已经能答出新物体。'
        : end && live
          ? '130 次回答都说奶油奶酪。接入语言监测前后，130 条动作完全相同。夹爪从未碰到奶油奶酪。'
          : end
            ? '20 次抽查，语言分支都答奶油奶酪。动作头控制的夹爪，13 秒内一次也没碰到它。'
            : t < 680
              ? '改令从一开始就交给了两路。语言回答没有送给动作头。'
              : t < 4180
                ? '左侧松开了牛奶。右侧示范先把牛奶带回桌面，给下一次抓取腾出手。'
                : t < 7900
                  ? '右侧示范已放回牛奶，机械臂开始移向奶油奶酪。左侧仍然没有碰到新物体。'
                  : t < 11200
                    ? '右侧夹爪在 7.90 秒首次接触奶油奶酪。左侧语言分支仍能说出新目标。'
                    : '回答物体名称和控制机械臂是两项不同的测试。说对名字，仍然可能做错动作。'
  text(caption, 40, 912, 29, light, true)
  text(
    live
      ? '仿真时间每步走 100 毫秒   ·   右侧按输入时间对齐答案，毫秒数为实际等待时间   ·   每步先发动作，等语言回复后再输入下一张图'
      : '仿真可等待计算   ·   接触每 20 毫秒记录一次   ·   两幅输入图每 100 毫秒更新   ·   语言答案来自对应时刻的离线续写，圆点表示抽查次数',
    40,
    989,
    21,
    grey,
  )
}
async function render() {
  const ff = spawn(
    'ffmpeg',
    [
      '-v',
      'error',
      '-y',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-s',
      W + 'x' + H,
      '-framerate',
      '25',
      '-i',
      'pipe:0',
      '-an',
      '-c:v',
      'libx264',
      '-threads',
      '5',
      '-crf',
      '16',
      '-preset',
      'fast',
      '-pix_fmt',
      'yuv420p',
      '-movflags',
      '+faststart',
      movie,
    ],
    { stdio: ['pipe', 'inherit', 'inherit'] },
  )
  const done = once(ff, 'close')
  async function submit(n) {
    const bytes = Buffer.from(can.data())
    for (let i = 0; i < n; i++) if (!ff.stdin.write(bytes)) await once(ff.stdin, 'drain')
  }
  let prev = -1,
    pic
  try {
    for (let j = 0; j <= 325; j++) {
      const tick = Math.min(129, Math.floor(j * 0.4))
      if (prev !== tick) pic = await loadImage(path.join(photos, String(tick).padStart(3, '0') + '.png'))
      prev = tick
      const ims = await Promise.all(
        runs.map((r) => loadImage(path.join(r.source, String(j).padStart(4, '0') + '.jpg'))),
      )
      if (j === 0) {
        draw(j, ims, pic, 'intro')
        await submit(65)
      }
      const phase = j === 17 ? 'contact' : j === 325 ? 'end' : 'live'
      draw(j, ims, pic, phase)
      if (j === 238) fs.writeFileSync(poster, can.toBuffer('image/jpeg', 94))
      await submit(j === 17 ? 36 : j === 325 ? 75 : 1)
    }
  } finally {
    ff.stdin.end()
  }
  assert.equal((await done)[0], 0)
}
render().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
