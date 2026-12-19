// node grip_monitor.cjs PRIVATE_ROOT MOVIE_MP4 FIRST_JPG PLAY_JPG [--check]
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { once } = require('node:events')
const { spawn } = require('node:child_process')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , root, output, first, play] = process.argv
const file = (...s) => path.join(root, ...s)
const read = (...s) => JSON.parse(fs.readFileSync(file(...s), 'utf8'))
const clips = read('step/monitor/index.json')
assert.deepEqual(
  clips.map((v) => v.name),
  ['023_1', '027_1', '010_1'],
)
const vocab = read('step/vocab.json')
const tags = new Map()
for (const d of ['.', 'direct', 'step']) {
  for (const line of fs.readFileSync(file(d, 'match_rows.jsonl'), 'utf8').trim().split('\n')) {
    const rec = JSON.parse(line)
    tags.set(rec.name, rec)
  }
}
const labels = {
  milk: '牛奶',
  butter: '黄油',
  'tomato sauce': '番茄酱',
  'cream cheese': '奶油奶酪',
}
const symbol = { 248044: '文本结束标记', 248045: '消息开始标记' }
const status = { hold: '仍接触夹爪', in: '已落入篮内', out: '已落在篮外', air: '已脱手' }
const W = 1600,
  H = 1000,
  F = 25
const canvas = createCanvas(W, H),
  c = canvas.getContext('2d')
const white = '#f2f8f7',
  cyan = '#73e3c8',
  dim = '#b6cbd1',
  gold = '#ffbe77',
  ink = '#0b1b25'
const start = 6800,
  end = Math.max(...clips.map((v) => v.times.at(-1))),
  total = start + end + 2200
function box(x, y, w, h, col, r = 0) {
  c.fillStyle = col
  c.beginPath()
  c.roundRect(x, y, w, h, r)
  c.fill()
}
function label(t, x, y, size, col = white, bold = false, max = W - 90, right = false) {
  c.font = (bold ? 'bold ' : '') + size + 'px "Noto Sans CJK SC",sans-serif'
  c.textBaseline = 'middle'
  c.fillStyle = col
  c.textAlign = right ? 'right' : 'left'
  const width = c.measureText(t).width
  assert(width <= max && (right ? x - width >= 0 : x + width <= W), String(t) + ' ' + width)
  c.fillText(String(t), x, y)
}
async function prepare() {
  for (const v of clips) {
    const i = Number(v.name.slice(0, 3)),
      r = vocab.rows[i - 10]
    assert.equal(i, r.i)
    assert.equal(v.outcome, 'in')
    const orig = read('step/watch/w' + v.name + '.json')
    assert.equal(v.open_step, orig.open)
    assert(orig.held)
    assert.equal(v.state[orig.open], 'hold')
    assert(v.times[v.open_step] <= v.open_ms && v.open_ms < v.times[v.open_step + 1])
    v.letter = r.runs[1][orig.open]
    assert.equal(v.letter.id, tags.get('zw' + v.name + '_raw').first)
    assert(symbol[v.letter.id])
    v.nouns = ['held', 'target'].map((k, j) => {
      const a = tags.get('zw' + v.name + '_' + k + 'c')
      assert(a.forced && a.diff === 0)
      assert(
        a.text
          .toLowerCase()
          .trim()
          .startsWith(r.names[j] + '.'),
      )
      return labels[r.names[j]]
    })
    v.view = await loadImage(file('step/watch/w' + v.name + '.png'))
    assert.equal(v.view.width, 400)
    v.imgs = []
    for (let j = 0; j <= 60; j++)
      v.imgs.push(
        await loadImage(file('step/monitor', v.name, String(j).padStart(3, '0') + '.jpg')),
      )
  }
}
function draw(elapsed) {
  const opening = elapsed < start,
    ms = Math.min(end, Math.max(0, elapsed - start))
  box(0, 0, W, H, ink)
  label(
    'QWEN4   /   LIBERO-OBJECT      ·      ' + (opening ? '01     事后补问' : '02     实际动作'),
    46,
    42,
    21,
    cyan,
    true,
  )
  label(
    opening ? '同一张图，语言头能读出什么？' : '目标说对了，手里的东西放到哪了？',
    43,
    102,
    41,
    white,
    true,
  )
  label(
    opening ? '定格在第一次准备松手时' : '从收到第一帧起    ' + (ms / 1000).toFixed(2) + ' 秒',
    W - 46,
    52,
    25,
    white,
    true,
    550,
    true,
  )
  label(
    opening ? '左边是外部相机，右边是腕部相机' : '按墙钟原速播放    ·    仿真等待每轮计算',
    W - 46,
    104,
    22,
    dim,
    false,
    585,
    true,
  )
  for (const [col, v] of clips.entries()) {
    const x = 43 + col * 510
    const [held, target] = v.nouns
    box(x, 158, 494, 653, '#142d38', 16)
    label('0' + (col + 1), x + 22, 198, 22, cyan, true)
    label(held + '   →   ' + target, x + 76, 196, 29, white, true, 393)
    label('新要求　先放回' + held + '，再拿' + target, x + 22, 241, 21, dim, false, 451)
    if (opening) {
      c.drawImage(v.view, x + 23, 274, 448, 224)
      label(
        '仿真 ' + (v.open_step / 10).toFixed(1) + ' 秒　·　松手命令发出前',
        x + 23,
        532,
        21,
        dim,
      )
      box(x + 23, 560, 448, 1, '#38505a')
      const line = (y, k, val, color) => {
        label(k, x + 23, y, 22, dim, false, 220)
        label(val, x + 471, y, 26, color, true, 245, true)
      }
      line(601, '直接接 LM head', symbol[v.letter.id], white)
      line(654, '问手里拿的物体', held, white)
      line(705, '问接下来的目标', target, cyan)
      const ranks = v.letter.rank.slice(0, 2).map((x) => x.toLocaleString('en-US'))
      label('两词开头原始排名　' + ranks.join('  /  '), x + 23, 768, 20, dim, false, 450)
    } else {
      const tick = v.times.findLastIndex((y) => y <= ms)
      assert(tick >= 0 && tick <= 60)
      c.drawImage(v.imgs[tick], x + 23, 273, 448, 448)
      const still = ms < v.open_ms
      const shade = still ? cyan : gold
      box(x + 23, 273, 448, 4, shade)
      box(x + 23, 277, 448, 43, '#091923dc')
      label('仿真 ' + (tick / 10).toFixed(1) + ' 秒', x + 37, 298, 20, white)
      label(
        still ? '尚未张开' : '首次下令张开 ' + (v.open_ms / 1000).toFixed(2) + ' 秒',
        x + 455,
        298,
        19,
        shade,
        true,
        296,
        true,
      )
      label('目标回答　' + target, x + 22, 763, 22, cyan, true, 248)
      label(status[v.state[tick]], x + 472, 763, 23, shade, true, 220, true)
    }
  }
  box(45, 848, 1510, 4, '#37515b')
  box(45, 848, 1510 * (opening ? elapsed / start : ms / end), 4, opening ? cyan : gold)
  let caption = '直接投影只预测下一词。分别补上“手里拿着……”和“目标物体是……”，三次都能说对两个名字。'
  let note =
    '两问在语言端独立续写，没有给备选词。排名取带空格的名称开头，按手中物体、改拿物体的顺序列出。'
  if (!opening) {
    caption =
      ms < 3400
        ? '三次都收到改令。动作头自己控制，语言回答没有送回去。'
        : '三件物体都被放进了原来指定的篮子。它们应该先被放回去。'
    note =
      ms < 6600
        ? '播放的是仿真记录。时间从收到改令后的第一帧算起，画面按当时每张图到达的时间更新。'
        : '这是从 13 组换物测试中选出的 3 个例子。每组仿真 6 秒，只检验第一件物体的落点。'
  }
  label(caption, 45, 897, 27, white, true, 1510)
  label(note, 45, 956, 22, dim, false, 1510)
}
async function main() {
  await prepare()
  for (const [file, ms] of [
    [first, 0],
    [play, start + 4500],
  ]) {
    draw(ms)
    fs.writeFileSync(file, canvas.toBuffer('image/jpeg', 95), { flag: 'wx' })
  }
  const count = Math.ceil((total * F) / 1000)
  if (process.argv.includes('--check')) {
    for (let i = 0; i < count; i += 7) draw((i * 1000) / F)
    draw(total)
    return
  }
  const p = spawn(
    'ffmpeg',
    [
      '-n',
      '-v',
      'error',
      '-f',
      'rawvideo',
      '-s',
      W + 'x' + H,
      '-pix_fmt',
      'rgba',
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
      '4',
      '-crf',
      '17',
      '-pix_fmt',
      'yuv420p',
      '-movflags',
      '+faststart',
      output,
    ],
    { stdio: ['pipe', 'ignore', 'inherit'] },
  )
  const closed = once(p, 'exit')
  for (let i = 0; i < count; i++) {
    draw((i * 1000) / F)
    if (!p.stdin.write(Buffer.from(c.getImageData(0, 0, W, H).data.buffer)))
      await once(p.stdin, 'drain')
  }
  p.stdin.end()
  assert.equal((await closed)[0], 0)
  console.log(count, 'frames', F, 'fps')
}
main().catch((err) => {
  console.error(err)
  process.exit(1)
})
