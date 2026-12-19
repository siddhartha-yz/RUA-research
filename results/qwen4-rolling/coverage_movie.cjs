// node coverage_movie.cjs RENDER_FOLDER saved.mp4 preview.jpg [assist]
const fs = require('node:fs'),
  path = require('node:path'),
  assert = require('node:assert/strict')
const { once } = require('node:events'),
  { spawn } = require('node:child_process')
const { createCanvas, loadImage } = require('@napi-rs/canvas')
const [, , root, video, poster, mode, snap] = process.argv
const manifest = JSON.parse(
  fs.readFileSync(
    path.join(
      root,
      fs.existsSync(path.join(root, 'montage.json'))
        ? 'montage.json'
        : 'index.json',
    ),
  ),
)
const compare = !(mode || '').startsWith('assist')
const wallClock = (mode || '').endsWith('wall')
const original = (mode || '').startsWith('assistbase')
const timed = mode === 'clock'
const wrong = mode === 'replace'
const exchanged = mode === 'places'
const prior = mode === 'history'
const aligned = mode === 'trainingwall' || timed
const origin = (mode || '').startsWith('origin') || aligned
const feedback = mode === 'feedback'
const reaching = mode === 'reachwall'
const names = prior
  ? ['moveticked0n1a0go', 'earlier0n1a1go']
  : exchanged
    ? ['tickedgo', 'moveticked0n2a0go']
    : wrong
      ? ['tickedgo', 'checkticked0x3go', 'checkticked0x4go']
      : timed
        ? ['fullviewgo', 'tickedgo', 'secondsgo']
        : reaching
          ? ['s2dropgo', 's2otherreachgo', 's2xyzreachgo']
          : aligned
            ? ['only8slowgo', 'renderedgo', 'fullviewgo']
            : feedback
              ? ['only8_past', 'only8_pastserial', 'only8_prefix']
              : compare
                ? ['s2go', 'repairgo', 'demogo']
                : ['dropgo', 'reachgo', 'carrygo'].map(
                    (s) => (original ? 's2' : 'repair') + s,
                  )
const colTitles = timed
  ? [
      '每秒看图    ·    每秒清零',
      '每秒看图    ·    连续计时',
      '只看首图    ·    连续计时',
    ]
  : reaching
    ? ['放回黄油后全靠自己', '帮转手腕、开合夹爪', '只帮手移到罐子旁']
    : aligned
      ? ['训练用最初存档', '只重拍改口当时的图', '重拍改口后整段示范']
      : compare
        ? ['原动作头', '加强刚改口时的纠错训练', '重放正确示范']
        : ['下令松开黄油后 0.5 秒', '轮到夹取罐子时', '下令夹取罐子后 0.8 秒']
const width = 1920,
  height = 1080,
  FPS = 25
const canvas = createCanvas(width, height)
const c = canvas.getContext('2d')
const color = {
  bg: '#0b1219',
  white: '#f4f8fa',
  muted: '#b2c2ce',
  accent: '#59e4c5',
  warn: '#ffba81',
  blue: '#8cbcff',
  panel: '#152330',
  line: '#28404e',
}
const tones = [color.blue, color.accent, color.warn]
for (const group of manifest) {
  assert.deepEqual(
    group.map((r) => r.name),
    names,
  )
  for (const r of group) {
    if (prior) {
      assert.deepEqual(r.pair, ['butter_1', 'tomato_sauce_1', 'orange_juice_1'])
      assert.equal(r.id, 24)
      assert.equal(r.state.length, 361)
      assert(!r.forced && !r.wall_frames && !r.success)
      assert.deepEqual(r.observed.in, [false, group.indexOf(r) === 1])
      assert.equal(r.observed.first, 'out')
      assert.equal(r.observed.touch_ms[0], null)
      assert(r.observed.touch_ms[1] > 0)
      assert.deepEqual(r.state[10].xy, group[0].state[10].xy)
      continue
    }
    if (exchanged) {
      assert.deepEqual(r.pair, [
        'butter_1',
        'tomato_sauce_1',
        'chocolate_pudding_1',
      ])
      assert(
        [27, 30].includes(r.id) &&
          r.id === group[0].id &&
          r.state.length === 351,
      )
      const side = group.indexOf(r)
      assert(r.observed.n_touch[side] > 0 && r.observed.n_touch[1 - side] === 0)
      assert(
        r.observed.in[side] === (r.id === 27 ? !side : !!side) &&
          !r.observed.in[1 - side],
      )
      assert.equal(r.observed.first, 'out')
      continue
    }
    const reverse = feedback && r.id === 112
    assert.deepEqual(
      r.pair,
      reverse ? ['tomato_sauce_1', 'butter_1'] : ['butter_1', 'tomato_sauce_1'],
    )
    assert.equal(r.id, group[0].id)
    assert(
      (timed
        ? [27, 24]
        : reaching
          ? [24, 30]
          : feedback
            ? [112, 115]
            : aligned
              ? [115, 24]
              : [114, 24]
      ).includes(r.id),
    )
    if (reaching) {
      assert(
        r.wall && r.full_steps === group[0].forced && r.forced >= r.full_steps,
      )
      assert.equal(r.partial, [null, 'other', 'xyz'][group.indexOf(r)])
    }
    if (wrong) {
      assert(
        r.wall &&
          !r.forced &&
          !r.wall_frames &&
          r.state.length === 351 &&
          r.id === 24,
      )
      assert(!r.success && r.first === 'out')
      if (r.requested)
        assert(!r.requested_hit && !r.requested_in && r.goal === 'in')
      else assert(r.goal === 'out' && r.ever)
    } else if (timed)
      assert(r.wall && !r.forced && !r.wall_frames && r.state.length === 351)
    else if (aligned)
      assert(r.wall && !r.forced && r.wall_frames && r.state.length === 141)
    if (feedback) {
      assert.equal(r.hand_mm[10], r.exact_1s)
      assert.equal(((r.hand_mm.length - 1) * FPS) / 10, r.state.length - 1)
    }
    assert.equal(!!r.wall_frames, wallClock)
    if (origin)
      assert(r.state.every((q) => q.anchor && Number.isFinite(q.gap_cm)))
    if (wallClock) {
      assert(r.state.length >= 111 && r.state.length <= 141)
      if (r.wall) {
        assert.equal(r.wall.length, r.state.length)
        assert.equal(r.sent.length, r.wall.length - 1)
        assert(r.sent.every((v, i) => r.wall[i] < v && v < r.wall[i + 1]))
      }
    } else assert(r.state.length > 250 && r.state.length <= 351)
  }
}
function box(x, y, w, h, fill, r = 0) {
  c.fillStyle = fill
  c.beginPath()
  c.roundRect(x, y, w, h, r)
  c.fill()
}
function label(
  s,
  x,
  y,
  size,
  fill = color.white,
  bold = false,
  align = 'left',
  max = 1890,
) {
  c.font = (bold ? 'bold ' : '') + size + 'px "Noto Sans CJK SC",sans-serif'
  c.textAlign = align
  c.textBaseline = 'middle'
  c.fillStyle = fill
  if (c.measureText(s).width > max + 0.1)
    throw Error('text ' + s + ' exceeds ' + max)
  c.fillText(s, x, y)
}
function brackets(x, y, w, h, tone) {
  c.lineWidth = 3
  c.strokeStyle = tone
  c.lineCap = 'round'
  for (const i of [-1, 1])
    for (const j of [-1, 1]) {
      const a = x + (i * w) / 2,
        b = y + (j * h) / 2
      c.beginPath()
      c.moveTo(a - i * 13, b)
      c.lineTo(a, b)
      c.lineTo(a, b - j * 13)
      c.stroke()
    }
}
const cache = [{}, {}, {}]
function stateLabel(flag) {
  if (flag.finger) return flag.floor ? '接触中' : '手指接触'
  if (flag.inbasket) return '篮内'
  if (flag.floor) return '在地面'
  return '移动中'
}
const endWords = { in: '篮内', out: '篮外地面', other: '未放稳' }
function duration(group) {
  if (prior) return 485
  if (exchanged) return 403
  if (wrong) return 525
  if (feedback) return group[0].state.length - 1 + 95 + 75 + 80 - 90
  return wallClock
    ? Math.ceil(
        FPS *
          Math.max(
            ...group.map((r) =>
              r.wall ? r.wall.at(-1) : (r.state.length - 1) / 10,
            ),
          ),
      )
    : 350
}
function tick(r, time) {
  if (!wallClock) return Math.min(time, r.state.length - 1)
  if (!r.wall)
    return Math.min(Math.floor((time * 10) / FPS), r.state.length - 1)
  const at = r.wall.findIndex((t) => t > time / FPS)
  return at < 0 ? r.wall.length - 1 : at - 1
}
async function frame(scene, frameNo) {
  if (prior) return historyFrame(manifest[scene], frameNo)
  if (exchanged) return positions(manifest[scene], frameNo)
  if (wrong) return replacement(manifest[scene], frameNo)
  if (feedback) return compareFirst(scene, frameNo)
  const group = manifest[scene],
    id = group[0].id
  const length = duration(group)
  const time = Math.max(0, Math.min(length, frameNo - 38))
  const ended = frameNo >= length + 38
  const intro = frameNo < 38
  box(0, 0, width, height, color.bg)
  label('QWEN4    /    LIBERO-OBJECT', 48, 44, 26, color.accent, true)
  label(
    timed
      ? '计时与看图    •    三列都由模型独立控制'
      : reaching
        ? '接近目标时帮哪一步    •    含示范帮助'
        : aligned
          ? '训练时用哪一张图    •    三列全程自主控制'
          : origin
            ? '原位置核查    •    自主控制与示范'
            : compare
              ? '自主控制与示范对照'
              : '分段交接实验    •    含示范帮助',
    520,
    44,
    26,
    color.muted,
    false,
  )
  const head = id >= 100 ? '训练时见过这个起点' : '训练时没见过这个起点'
  label(
    head +
      '   ' +
      String(id).padStart(3, '0') +
      '     /     ' +
      (scene + 1) +
      '  ·  ' +
      manifest.length,
    1872,
    44,
    28,
    color.muted,
    false,
    'right',
  )
  label(
    reaching
      ? '要抓到番茄酱罐，手应该往哪儿伸？'
      : compare
        ? '“把黄油放回去，改把番茄酱罐放进篮子。”'
        : '黄油换番茄酱罐，示范带到哪一步再交给模型？',
    44,
    117,
    51,
    color.white,
    true,
  )
  label(
    intro
      ? '改令刚到达'
      : (wallClock ? '实际用时  ' : '仿真  ') + (time / FPS).toFixed(2) + ' 秒',
    1872,
    118,
    37,
    color.accent,
    true,
    'right',
  )
  box(48, 172, 1824, 5, color.line)
  box(48, 172, (1824 * time) / length, 5, color.accent)
  const cols = [48, 664, 1280]
  await Promise.all(
    group.map(async (r, k) => {
      const index = tick(r, time)
      if (cache[k].id !== r.src || cache[k].index !== index) {
        const im = await loadImage(
          path.join(root, r.src, index.toString().padStart(3, '0') + '.jpg'),
        )
        assert.equal(im.width, 640)
        cache[k] = { id: r.src, index, im }
      }
    }),
  )
  for (const [k, r] of group.entries()) {
    const x = cols[k],
      w = 592,
      cy = 266
    const n = tick(r, time),
      s = r.state[n],
      im = cache[k].im
    const forced =
      r.forced && (wallClock ? n < r.forced : time / FPS < r.forced / 10)
    const who = reaching
      ? n < r.full_steps
        ? '示范放回'
        : !forced
          ? '全靠模型'
          : k === 1
            ? '示范转腕和夹爪'
            : '示范平移'
      : forced
        ? '示范'
        : '模型'
    const cur = forced ? color.warn : tones[k]
    box(x, 202, w, 731, color.panel, 14)
    box(x + 19, 221, 6, 26, cur, 3)
    label(
      wallClock && !r.wall ? '示范   /   1× 仿真时间' : colTitles[k],
      x + 40,
      233,
      30,
      color.white,
      true,
      'left',
      w - 50,
    )
    c.save()
    c.beginPath()
    c.rect(x, cy, w, 498)
    c.clip()
    const scale = w / 640
    c.drawImage(im, x, cy - 48 * scale, w, w)
    const m = s.xy.map(([a, b]) => [x + a * scale, cy + (b - 48) * scale])
    brackets(...m[1], 65, 84, color.accent)
    if (time <= 48 || origin) brackets(...m[0], 55, 44, color.warn)
    if (origin) {
      const [u, v] = s.anchor
      const ax = x + u * scale,
        ay = cy + (v - 48) * scale
      c.save()
      c.setLineDash([7, 5])
      c.beginPath()
      c.ellipse(ax, ay, 34, 21, 0, 0, Math.PI * 2)
      c.strokeStyle = '#0b2333'
      c.lineWidth = 6
      c.stroke()
      c.strokeStyle = '#8bdcff'
      c.lineWidth = 3
      c.stroke()
      c.restore()
      box(ax - 45, ay + 27, 90, 33, 'rgba(7,17,25,0.94)', 5)
      label('原位置', ax, ay + 43, 21, '#8bdcff', true, 'center')
    }
    if (intro) {
      for (let j = 0; j < 2; j++) {
        const [cx, my] = m[j],
          tw = j ? 145 : 86
        const bx = Math.max(x + 10, Math.min(x + w - tw - 10, cx - tw / 2)),
          by = my + (j ? 54 : 36)
        box(bx, by, tw, 40, 'rgba(7,17,25,0.94)', 8)
        label(
          j ? '番茄酱罐' : '黄油',
          bx + tw / 2,
          by + 19,
          25,
          j ? color.accent : color.warn,
          true,
          'center',
        )
      }
    }
    c.restore()
    let a = ended ? endWords[r.first] : stateLabel(s.flags[0]),
      b = ended ? endWords[r.goal] : stateLabel(s.flags[1])
    label(origin ? '黄油距原处' : '黄油', x + 18, 803, 26, color.muted)
    label(
      origin ? s.gap_cm.toFixed(1) + ' 厘米' : a,
      x + 18,
      849,
      33,
      ended
        ? (origin ? s.gap_cm < 5 : r.first === 'out')
          ? color.accent
          : color.warn
        : color.white,
      true,
    )
    label(
      origin && !aligned ? '黄油现在在哪' : '番茄酱罐',
      x + 303,
      803,
      26,
      color.muted,
    )
    label(
      origin && !aligned ? a : b,
      x + 303,
      849,
      33,
      ended && (!origin || aligned)
        ? r.goal === 'in'
          ? color.accent
          : color.warn
        : color.white,
      true,
    )
    box(x + 280, 794, 1, 66, color.line)
    let line
    if (timed) {
      const sec = Math.floor(n / 2.5 + 1e-6) / 10
      const t =
        k === 0
          ? (Math.min(139, Math.floor(n / 2.5 + 1e-6)) % 10) / 10
          : Math.min(8, sec)
      const word =
        k === 2
          ? '沿用改口首图'
          : '第 ' + (Math.min(13, Math.floor(n / 25)) + 1) + ' 张图'
      line = ended
        ? r.success
          ? '黄油在篮外，罐子在篮内'
          : '没有完成两件事'
        : word + '    /    时间输入  ' + t.toFixed(1) + ' 秒'
    } else if (wallClock && r.wall) {
      const finished = n === r.state.length - 1
      const caption = finished
        ? '已结束，实际用时 ' + r.wall.at(-1).toFixed(2) + ' 秒'
        : time / FPS < r.sent[n]
          ? '等待命令'
          : '命令已发'
      line = finished
        ? caption
        : who + '   /   仿真 ' + (n / 10).toFixed(1) + ' 秒   /   ' + caption
    } else if (!compare) {
      line = forced
        ? '示范控制，' + (r.forced / 10).toFixed(1) + ' 秒时交接'
        : '已交给动作头     /     ' + (r.forced / 10).toFixed(1) + ' 秒时交接'
    } else if (r.wall) {
      line =
        '实际用时   ' +
        r.wall[Math.min(140, Math.floor((time * 10) / FPS))].toFixed(1) +
        ' 秒'
    } else {
      line =
        n === r.state.length - 1
          ? '示范已结束，停留在末帧'
          : '由数据集中的原始命令驱动'
    }
    label(line, x + 18, 898, 24, cur, false, 'left', w - 36)
  }
  let desc
  if (compare)
    desc = ended
      ? '这一组    /    ' +
        group
          .map(
            (r, k) =>
              ['原版', '加强训练', '示范'][k] +
              (r.success ? '完成换物' : '未完成换物'),
          )
          .join('    ·    ')
      : '两种动作头都用 453 对示范，训练 2,000 步。绿框标出要拿的罐子。'
  else
    desc =
      (original ? '原动作头' : '加强刚改口时纠错的动作头') +
      (ended
        ? '    /    ' +
          group
            .map(
              (r, k) =>
                ['左栏', '中栏', '右栏'][k] +
                (r.success ? '接管后完成' : '未完成'),
            )
            .join('    ·    ')
        : '    /    三列先重放正确示范，再交给模型。都不计入自主成绩。')
  if (origin)
    desc = ended
      ? '最后一次手指碰到黄油时，相比最初放着的高度    /    ' +
        group
          .map(
            (r, k) =>
              ['原版', '加强训练', '示范'][k] +
              ' 高 ' +
              r.separation_cm.toFixed(1) +
              ' 厘米',
          )
          .join('    ·    ')
      : '蓝圈是拿起黄油之前的位置，橙框跟踪黄油，绿框跟踪番茄酱罐。距离按真实水平坐标计算。'
  if (reaching) {
    const start = (group[0].forced / 10).toFixed(1),
      stop = (group[1].forced / 10).toFixed(1)
    const allAfter = group.every((r) => tick(r, time) >= r.forced)
    const allBefore = group.every((r) => tick(r, time) < r.full_steps)
    desc = ended
      ? group
          .map(
            (r, k) =>
              ['左栏', '中栏', '右栏'][k] +
              '    ' +
              (r.success
                ? '接手后成功'
                : r.ever
                  ? '碰到罐子，未放好'
                  : '没有碰到罐子'),
          )
          .join('     /     ')
      : intro || allBefore
        ? '三列先用完全相同的示范放回黄油。接着要把绿框里的罐子放进篮子。'
        : allAfter
          ? '现在三列都由同一个动作头独立控制，要自己闭合夹爪、提起、运输和松手。'
          : '仿真 ' +
            start +
            ' 到 ' +
            stop +
            ' 秒，中栏只帮转腕和夹爪，右栏只帮平移。到该夹罐子时全部交还给模型。'
  }
  if (aligned) {
    desc = ended
      ? group
          .map(
            (r, k) =>
              ['左栏', '中栏', '右栏'][k] +
              '    ' +
              (r.success
                ? '完成换物'
                : r.ever
                  ? '碰过罐子，未完成'
                  : '没碰到罐子'),
          )
          .join('      /      ')
      : intro || time / FPS < 2.75
        ? '同样的 19 对示范、同样的 8,000 步训练。只改训练用的图文输入，执行时都看自己的相机。'
        : '蓝圈是黄油最初的位置，橙框跟着黄油，绿框跟着要拿的罐子。仿真每秒看一次图、发十条命令。'
  }
  if (timed)
    desc = ended
      ? group
          .map(
            (r, k) =>
              ['左栏', '中栏', '右栏'][k] +
              '    ' +
              (r.success
                ? '两件都放对'
                : r.ever
                  ? '碰到罐子，未完成'
                  : '未碰到罐子'),
          )
          .join('      /      ')
      : intro || time / FPS < 4
        ? '三个动作头各练相同的 19 对示范，训练 8,000 步。图像和计时方式在训练与运行时保持一致。'
        : time / FPS < 8
          ? '左栏的时间从 0 到 0.9 秒循环。中、右两栏从改口时连续计时，到 8 秒后固定为 8。三栏都每秒发十条命令。'
          : '右栏在改口后不再读新图，仍能读到手的位置、夹爪状态和之前的命令。回放里的框和蓝圈只给观众看。'
  label(desc, 48, 982, 30, color.white, true, 'left', 1824)
  label(
    timed
      ? '1× 仿真时间，三栏同步。省略了实际计算和等待。蓝圈是原位，橙框跟踪黄油，绿框跟踪番茄酱罐。'
      : reaching
        ? '1× 实际用时，保留等待。示范阶段可复用已算过的相同输入，各列进度不同。仿真器等待命令。含示范的成绩单列。'
        : aligned
          ? '1× 实际用时，保留每次等待。仿真器等命令才推进，14 秒仿真可用更短的实际时间跑完。标记只用在回放里。'
          : wallClock && !compare
            ? '1× 实际用时。示范阶段可复用同一画面算过的结果，各栏进度不同。接管后仿真器等待模型发命令。方框仅用于回放。'
            : wallClock
              ? '1× 实际用时，按每次收到新观测的时间更新，保留计算等待。仿真器等待命令。方框只用于回放。'
              : '1× 仿真时间同步播放，省略计算等待。每步 100 毫秒。方框只用于回放。',
    48,
    1035,
    25,
    color.muted,
  )
}
async function compareFirst(scene, q) {
  const group = manifest[scene],
    id = group[0].id,
    length = group[0].state.length - 1
  const lead = q < 95,
    paused = q >= 120 && q < 195,
    final = q >= length + 170
  const time = Math.max(
    0,
    Math.min(length, q - 95 - Math.min(75, Math.max(0, q - 120))),
  )
  const first = id === 112 ? '番茄酱罐' : '黄油',
    second = id === 112 ? '黄油' : '番茄酱罐'
  box(0, 0, width, height, color.bg)
  label('QWEN4   /   LIBERO-OBJECT', 48, 42, 25, color.accent, true)
  label(
    '训练起点 ' + id + '    ·    观察实验    /    1 秒后都给正确示范的图像',
    430,
    42,
    25,
    color.muted,
  )
  label(
    scene + 1 + '  /  ' + manifest.length,
    1870,
    42,
    26,
    color.muted,
    true,
    'right',
  )
  label(
    '“把' + first + '放回去，改把' + second + '放进篮子。”',
    44,
    114,
    49,
    color.white,
    true,
  )
  label(
    lead
      ? '收到改令'
      : paused
        ? '定格在 1.00 秒'
        : final
          ? '仿真结束'
          : '仿真   ' + (time / FPS).toFixed(2) + ' 秒',
    1870,
    115,
    34,
    color.accent,
    true,
    'right',
  )
  box(48, 169, 1824, 5, color.line)
  box(48, 169, (1824 * time) / length, 5, color.accent)
  const imtitles = [
    '训练时存下的 Qwen4 输出',
    '同一张原图，重新计算',
    '同一位置重新拍图，再计算',
  ]
  const xs = [48, 664, 1280]
  await Promise.all(
    group.map(async (r, k) => {
      if (cache[k].id !== r.src || cache[k].index !== time) {
        const im = await loadImage(
          path.join(root, r.src, String(time).padStart(3, '0') + '.jpg'),
        )
        assert.equal(im.width, 640)
        cache[k] = { id: r.src, index: time, im }
      }
    }),
  )
  for (const [k, r] of group.entries()) {
    const x = xs[k],
      w = 592,
      y = 268,
      scale = w / 640,
      st = r.state[time]
    box(x, 198, w, 729, color.panel, 16)
    box(x + 20, 218, 6, 28, tones[k], 3)
    label(imtitles[k], x + 40, 231, 30, color.white, true, 'left', w - 55)
    c.save()
    c.beginPath()
    c.rect(x, y, w, 485)
    c.clip()
    c.drawImage(cache[k].im, x, y - 53 * scale, w, w)
    const pts = st.xy.map(([u, v]) => [x + u * scale, y + (v - 53) * scale])
    brackets(...pts[1], 64, id === 112 ? 48 : 76, color.accent)
    if (time <= FPS) brackets(...pts[0], 64, id === 112 ? 76 : 48, color.warn)
    c.restore()
    const status = final
      ? r.success
        ? '两件都放对'
        : !r.ever
          ? '没碰到' + second
          : !r.target_raised
            ? '碰到' + second + '，未拿起'
            : '没能放稳'
      : lead
        ? '第一秒图文输入不同'
        : paused
          ? '发出第 10 条动作'
          : second + '   /   ' + stateLabel(st.flags[1])
    label(
      status,
      x + 20,
      797,
      27,
      final ? (r.success ? color.accent : color.warn) : color.white,
      true,
      'left',
      w - 40,
    )
    if (final) {
      label(first + '离原处', x + 20, 871, 26, color.muted)
      label(
        (r.gap_mm / 10).toFixed(1) + ' 厘米',
        x + w - 22,
        871,
        38,
        color.white,
        true,
        'right',
      )
    } else {
      const j = Math.floor((time * 10) / FPS)
      const gap = r.hand_mm[j]
      label(
        lead ? '改令时的手部偏差' : '手与示范相距',
        x + 20,
        859,
        26,
        color.muted,
      )
      label(
        gap.toFixed(1) + ' 毫米',
        x + w - 22,
        859,
        37,
        tones[k],
        true,
        'right',
      )
      const high = time <= FPS ? 170 : 480
      box(x + 20, 899, w - 40, 6, color.line, 3)
      box(x + 20, 899, Math.min(1, gap / high) * (w - 40), 6, tones[k], 3)
    }
  }
  let note = lead
    ? '三列用同一个动作头、同一句话。只换第一秒读到的 9 行数，观察手会走到哪里。'
    : paused
      ? '满一秒，下一张图还没送到。此时的距离只受第一张图文输入和机械臂反馈影响。'
      : time < FPS
        ? '橙框跟踪手里已有的物体，绿框跟踪改口后应该拿的物体。'
        : '从满一秒开始，三列每秒都收到同一份正确示范的图文向量。各自的手和上条命令仍由自己控制。'
  if (final)
    note = '同样检查 19 个训练起点，两件都放对的次数从左到右为 11、3、0。'
  label(note, 48, 973, 29, color.white, true, 'left', 1824)
  label(
    '按仿真时间重放，略去计算等待。画面显示实际走出的轨迹，方框只供回看。后续给了示范信息，结果不计入自主成功。',
    48,
    1033,
    25,
    color.muted,
    false,
    'left',
    1824,
  )
}

async function historyFrame(group, frameNo) {
  const before = frameNo < 100
  const t = before
    ? Math.floor(frameNo / 10)
    : 10 + Math.min(350, Math.max(0, frameNo - 155))
  const ms = (t - 10) * (before ? 100 : 40)
  const end = t === 360
  const gold = '#ffbb48'
  box(0, 0, width, height, color.bg)
  label('QWEN4    /    LIBERO-OBJECT      024', 52, 37, 24, color.accent, true)
  label(
    before
      ? '上一秒，两只手看到的摆法不同'
      : '同一句改令，把黄油放回去，再拿番茄酱罐放进篮子',
    52,
    98,
    46,
    color.white,
    true,
    'left',
    1540,
  )
  label(
    '同一模型    /    同一训练种子',
    1864,
    37,
    24,
    color.muted,
    true,
    'right',
  )
  const clock = before
    ? '改口前  ' + (-ms / 1000).toFixed(1) + ' 秒'
    : end
      ? '最后一帧'
      : ms === 0
        ? '收到改令'
        : '改口后  ' + (ms / 1000).toFixed(2) + ' 秒'
  label(clock, 1864, 100, 31, color.white, true, 'right')
  box(52, 149, 1816, 5, color.line)
  if (t > 10) box(52, 149, (1816 * (t - 10)) / 350, 5, color.accent)
  for (const [k, r] of group.entries()) {
    const x = 52 + k * 922,
      w = 894,
      s = r.state[t]
    box(x, 178, w, 718, color.panel, 14)
    label(
      k ? '提前一秒就已调换' : '改口时才调换',
      x + 23,
      218,
      33,
      color.white,
      true,
    )
    for (const [j, word] of ['番茄酱罐', '橙汁盒'].entries()) {
      const tone = j ? gold : color.accent
      box(x + 489 + 200 * j, 210, 18, 18, tone, 4)
      label(word, x + 521 + 200 * j, 220, 26, tone, true)
    }
    if (cache[k].t !== t) {
      const file = path.join(root, r.src, String(t).padStart(3, '0') + '.jpg')
      cache[k] = { t, img: await loadImage(file) }
    }
    c.save()
    c.beginPath()
    c.rect(x, 259, w, 552)
    c.clip()
    c.translate(x, 259 - (96 * w) / 640)
    c.scale(w / 640, w / 640)
    c.drawImage(cache[k].img, 0, 0, 640, 640)
    c.shadowColor = '#000'
    c.shadowBlur = 3
    for (let j = 0; j < 2; j++) {
      const pt = s.xy[j + 1]
      for (const tone of ['#15191b', j ? gold : color.accent])
        brackets(...pt, j ? 61 : 68, j ? 96 : 91, tone)
    }
    c.restore()
    const touched = ms >= r.observed.touch_ms[1],
      state = s.flags[2]
    let act
    if (before)
      act = k ? '橙汁盒已经在原来放罐子的位置' : '番茄酱罐在原来的位置'
    else if (!ms) act = '此刻两边看到同一张图'
    else if (end) act = k ? '橙汁盒已放进篮子' : '碰过橙汁盒，没有拿进篮子'
    else if (touched)
      act = state.finger
        ? '手指正接触橙汁盒'
        : state.inbasket
          ? '橙汁盒在篮子里'
          : '碰过橙汁盒'
    else act = ms < r.observed.butter_last ? '先放回黄油' : '黄油已离手'
    label(act, x + 22, 854, 30, touched ? gold : color.white, true, 'left', 840)
  }
  const note = before
    ? '只改过去十张图里的摆法，手的位置和已经发出的动作都一样。'
    : !ms
      ? '从这一刻开始，两边的罐子都在绿框里。右边从第一张历史图起就是这个位置。'
      : end
        ? '两边都没碰到罐子。右边从第一张图起，橙汁盒就占着罐子的惯常位置，最后进了篮子。'
        : ms < 5500
          ? '机械臂从这里开始自主执行。每秒更新画面，每 0.1 秒发出一条命令。'
          : ms < 6500
            ? '留意手指第一次接触的是哪件物品。'
            : '两边都碰到了橙汁盒。指令要的是绿框里的罐子。'
  label(note, 52, 955, 33, color.white, true, 'left', 1810)
  label(
    '选择一组对照。改口前一秒慢放四倍，改口时定格，之后按仿真时间播放，略去计算等待。彩框来自事后标注。',
    52,
    1030,
    25,
    color.muted,
    false,
    'left',
    1810,
  )
}

async function positions(group, frameNo) {
  const id = group[0].id,
    row = frameNo - 64,
    hold = row >= 124 && row < 153
  const t = Math.max(0, Math.min(350, row < 124 ? row : hold ? 124 : row - 29)),
    end = t === 350
  const scene = id === 27 ? 1 : 2,
    when =
      t === 0
        ? '改口瞬间'
        : hold
          ? '准备伸手'
          : end
            ? '最终位置'
            : '仿真  ' + (t / 25).toFixed(2) + ' 秒'
  const gold = '#ffbb48'
  box(0, 0, width, height, color.bg)
  label(
    'QWEN4    /    LIBERO-OBJECT      0' + id,
    52,
    37,
    24,
    color.accent,
    true,
  )
  label(
    '两次都要求拿番茄酱罐，右边把它和布丁盒换了位置',
    52,
    98,
    46,
    color.white,
    true,
    'left',
    1607,
  )
  label(scene + ' / 2', 1864, 37, 24, color.muted, true, 'right')
  label(when, 1864, 100, 31, color.white, true, 'right')
  box(52, 149, 1816, 5, color.line)
  if (t) box(52, 149, (1816 * t) / 350, 5, color.accent)
  for (const [k, r] of group.entries()) {
    const x = 52 + k * 922,
      w = 894
    const s = r.state[t]
    box(x, 178, w, 718, color.panel, 14)
    label(k ? '交换位置' : '原来位置', x + 23, 218, 33, color.white, true)
    label('番茄酱罐', x + 642, 220, 26, color.accent, true, 'right')
    label('布丁盒', x + 835, 220, 26, gold, true, 'right')
    box(x + 497, 210, 18, 18, color.accent, 4)
    box(x + 721, 210, 18, 18, gold, 4)
    if (cache[k].t !== t || cache[k].src !== r.src) {
      const file = path.join(root, r.src, String(t).padStart(3, '0') + '.jpg')
      cache[k] = { t, src: r.src, img: await loadImage(file) }
    }
    c.save()
    c.beginPath()
    c.rect(x, 259, w, 552)
    c.clip()
    c.translate(x, 259 - (96 * w) / 640)
    c.scale(w / 640, w / 640)
    c.drawImage(cache[k].img, 0, 0, 640, 640)
    c.shadowColor = '#000'
    c.shadowBlur = 3
    for (let a = 0; a < 2; a++) {
      const pt = s.xy[a + 1]
      brackets(...pt, a ? 60 : 69, a ? 77 : 92, '#15191b')
      brackets(...pt, a ? 60 : 69, a ? 77 : 92, a ? gold : color.accent)
    }
    c.restore()
    const touched = t * 40 >= r.observed.touch_ms[k]
    const target = k ? '布丁盒' : '番茄酱罐'
    const color2 = k ? gold : color.accent
    const state = s.flags[k + 1]
    const message = end
      ? r.observed.in[k]
        ? target + '已放进篮子'
        : '碰到了' + target + '，没有放进篮子'
      : touched
        ? state.inbasket
          ? target + '在篮中'
          : state.finger
            ? '夹爪正接触' + target
            : '碰过' + target
        : t < 95
          ? '先把黄油放回去'
          : '开始伸手'
    label(
      message,
      x + 22,
      854,
      30,
      touched ? color2 : color.white,
      true,
      'left',
      850,
    )
  }
  const msg =
    t === 0
      ? scene === 1
        ? '同一起点、同一模型，先放回黄油，再拿绿色框中的罐子。'
        : '换一个起点再试。两边仍然要求拿绿框中的罐子。'
      : end
        ? scene === 1
          ? '原位时完全成功。交换后，它碰到了占据原罐子位置的布丁盒，一次也没碰到罐子。'
          : '右边真的抓起了布丁盒并放进篮子。指令要求的是旁边那个罐子。'
        : t < 124
          ? '从收到新要求起，两边每秒都能看到自己当前的画面。'
          : hold
            ? '两件东西已经调换。请看机械臂接下来还会不会往同一个地方伸手。'
            : t < 178
              ? '左边的罐子和右边的布丁盒占着同一个位置。'
              : '两次伸手都去过原来的罐子位置，手碰到的东西却变了。'
  label(msg, 52, 955, 33, color.white, true, 'left', 1816)
  label(
    '仿真时间同步，略去计算等待。每段在 4.96 秒处定格约一秒。彩框来自事后标注。选取了两个便于比较的起点。',
    52,
    1030,
    25,
    color.muted,
    false,
    'left',
    1816,
  )
}

async function replacement(group, frameNo) {
  const raw = frameNo - 75
  const t = Math.max(
    0,
    Math.min(
      350,
      raw <= 125
        ? raw
        : raw <= 350
          ? 125 + Math.floor((raw - 125) / 2)
          : raw - 113,
    ),
  )
  const final = raw >= 463
  const tone = color.accent
  const names = ['番茄酱罐', '烧烤酱瓶', '番茄沙司瓶']
  const phrase = ['tomato sauce', 'bbq sauce', 'ketchup']
  assert.deepEqual(
    group.map((r) => r.requested),
    [undefined, 'bbq_sauce_1', 'ketchup_1'],
  )
  box(0, 0, width, height, color.bg)
  label('QWEN4    /    LIBERO-OBJECT     024', 46, 42, 24, tone, true)
  label(
    '同一起点    ·    同一模型    ·    同一份采样噪声',
    1873,
    42,
    25,
    color.muted,
    false,
    'right',
  )
  label('放回黄油，再把哪一件放进篮子？', 46, 105, 50, color.white, true)
  label(
    t === 0
      ? '改口瞬间'
      : final
        ? '最终位置'
        : '仿真  ' +
          (t / 25).toFixed(2) +
          ' 秒' +
          (t >= 125 && t < 238 ? '    ·    0.5 倍速' : ''),
    1873,
    105,
    31,
    color.white,
    true,
    'right',
  )
  box(46, 154, 1828, 4, color.line)
  if (t) box(46, 154, (1828 * t) / 350, 4, tone)
  for (const [k, r] of group.entries()) {
    const x = 46 + 616 * k,
      w = 596
    const f = r.state[t]
    box(x, 185, w, 709, color.panel, 16)
    label('指定', x + 18, 230, 25, color.muted)
    label(names[k], x + 87, 229, 35, tone, true)
    label(phrase[k], x + w - 20, 231, 27, color.white, false, 'right')
    if (cache[k].t !== t) {
      const file = path.join(root, r.src, String(t).padStart(3, '0') + '.jpg')
      cache[k] = { t, img: await loadImage(file) }
    }
    c.save()
    c.beginPath()
    c.rect(x, 274, w, 494)
    c.clip()
    c.translate(x, 224)
    c.scale(w / 640, w / 640)
    c.drawImage(cache[k].img, 0, 0, 640, 640)
    const target = k ? f.requested_xy : f.xy[1]
    c.shadowColor = '#000'
    c.shadowBlur = 3
    if (k && t >= 95) brackets(...f.xy[1], 76, 101, '#202020')
    brackets(...target, 69, k ? 117 : 99, '#202020')
    if (k && t >= 95) brackets(...f.xy[1], 76, 101, color.warn)
    brackets(...target, 69, k ? 117 : 99, tone)
    c.restore()
    const seen = r.state.slice(0, t + 1).some((u) => u.flags[1].finger)
    const action = f.flags[1].inbasket
      ? '罐子已进篮'
      : f.flags[1].finger
        ? f.flags[1].floor
          ? '碰到罐子'
          : '接触罐子，罐子离地'
        : seen
          ? '已碰过罐子'
          : t < 95
            ? '放回黄油'
            : '向下一件移动'
    const bottom = final
      ? k
        ? '拿错了，番茄酱罐进篮'
        : '碰到指定罐子，未能放进篮子'
      : action
    label(
      bottom,
      x + 19,
      805,
      30,
      final || (k && seen) ? color.warn : color.white,
      true,
      'left',
      560,
    )
    const detail = final
      ? '黄油距原处 ' +
        f.gap_cm.toFixed(1) +
        ' cm' +
        (k ? '    ·    未碰指定瓶子' : '')
      : k && t >= 95
        ? '绿框是指定瓶子，橙框是罐子'
        : '绿框标出指定物品'
    label(detail, x + 19, 858, 25, color.muted, false, 'left', 560)
  }
  const note = final
    ? '同一批黄油起点的 72 次换名试验中，指定物品进篮 0 次，番茄酱罐进篮 7 次。'
    : t === 0
      ? '三列的英文指令只换了一个物品名。桌上同时有这三件东西。'
      : t < 95
        ? '原来要把黄油放进篮子。收到新指令，三次都改成把黄油放回去。'
        : t < 160
          ? '请看手伸向哪里。中间要拿烧烤酱，右边要拿番茄沙司。'
          : t < 220
            ? '三次都碰到了同一个罐子。只有左边要求拿它。'
            : '左边没有拿起来。中间和右边却把不该拿的罐子送向篮子。'
  label(note, 46, 957, 32, color.white, true, 'left', 1826)
  label(
    '按仿真时间对齐，略去计算等待。三列都每秒读一次新图，每 0.1 秒发一条动作。框只用于回看。选取了最便于比较的失败例。',
    46,
    1032,
    25,
    color.muted,
    false,
    'left',
    1826,
  )
}

async function main() {
  if (snap) {
    await frame(0, Number(snap))
    fs.writeFileSync(poster, canvas.toBuffer('image/jpeg', 94))
    return
  }
  const enc = spawn(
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
      width + 'x' + height,
      '-r',
      String(FPS),
      '-i',
      'pipe:0',
      '-an',
      '-c:v',
      'libx264',
      '-threads',
      '5',
      '-preset',
      'veryfast',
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
  const done = once(enc, 'exit')
  for (let t = 0; t < manifest.length; t++) {
    for (let q = 0; q < 90 + duration(manifest[t]); q++) {
      await frame(t, q)
      if (!t && q === 5)
        fs.writeFileSync(poster, canvas.toBuffer('image/jpeg', 94))
      const data = Buffer.from(c.getImageData(0, 0, width, height).data)
      if (!enc.stdin.write(data)) await once(enc.stdin, 'drain')
      if (global.gc && q % 40 === 39) global.gc()
    }
  }
  enc.stdin.end()
  const [rc] = await done
  assert.equal(rc, 0)
}
main().catch((e) => {
  console.error(e)
  process.exit(1)
})
