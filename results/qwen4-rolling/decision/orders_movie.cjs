// Post-hoc annotations of audited 1x physics playback. No thought transcript.
const fs = require('node:fs'),
  path = require('node:path'),
  zlib = require('node:zlib')
const {
  encoder,
  loadImage,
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
const [, , dir, movie, archive] = process.argv
const rows = JSON.parse(zlib.gunzipSync(fs.readFileSync(archive)))
const modes = ['short', 'serial', 'overlap']
const titles = ['直接选物', '放回后再推理', '边放回边推理']
const colors = [coral, gold, mint]
const success = (r) => r.audit.success
const score = (m) =>
  rows.filter((r) => r.label.slice(0, -3) === m).filter(success).length
function get(label) {
  let r = rows.find((v) => v.label === label)
  if (!r || r.i !== 24 || r.late !== 0 || !r.clock || r.audit.sim_error > 1e-7)
    throw Error(label)
  let p = path.join(dir, '024', label),
    meta = JSON.parse(fs.readFileSync(path.join(p, 'info.json')))
  if (!meta.clock || meta.goal !== r.goal || meta.points.length !== 351)
    throw Error(label)
  return {
    r,
    p,
    meta,
    frame: (j) => loadImage(path.join(p, String(j).padStart(3, '0') + '.jpg')),
  }
}
function photo(meta, img, x, y, j, w, h) {
  ctx.save()
  ctx.beginPath()
  ctx.roundRect(x, y, w, h, 14)
  ctx.clip()
  const dh = (844 * h) / w,
    top = (860 - dh) / 2 + 11
  ctx.drawImage(img, 8, top, 844, dh, x, y, w, h)
  const [tx, ty] = meta.points[j][1],
    cx = x + ((tx - 8) * w) / 844,
    cy = y + ((ty - top) * h) / dh
  circle(cx, cy, (30 * w) / 560, '#17292edb', 6)
  circle(cx, cy, (30 * w) / 560, mint, 3.4)
  ctx.restore()
}
async function panels(seq, j) {
  const sec = j / 25
  for (let m = 0; m < 3; m++) {
    const { r, frame, meta } = seq[m],
      x = 60 + m * 607,
      c = colors[m]
    box(x, 226, 584, 691, panel, 20)
    text(titles[m], x + 19, 269, 34, c, true)
    if (j === 350)
      text(
        success(r) ? '完成' : '未完成',
        x + 561,
        269,
        26,
        success(r) ? mint : coral,
        true,
        'right',
      )
    photo(meta, await frame(j), x + 13, 312, j, 558, 397)
    const plan = r.events[1],
      known = sec >= plan.observed / 10,
      ready = sec >= plan.required / 10
    const picked = known
      ? '选了' + names[plan.code]
      : sec < plan.at / 10
        ? '还没开始选物'
        : m === 0
          ? '正在直接作答'
          : '正在推理订单'
    text(
      picked,
      x + 23,
      758,
      32,
      known && plan.code !== r.goal ? coral : paper,
      true,
    )
    if (known)
      text(
        (plan.ms / 1000).toFixed(2) + ' 秒',
        x + 562,
        758,
        25,
        gray,
        false,
        'right',
      )
    const move = r.events
      .filter((a) => a.used !== null && a.used <= sec * 10)
      .at(-1)
    const action = !move
      ? '等第一条命令'
      : ready && !known
        ? '放回完成，等新决定'
        : words[move.code]
    text('当前命令   ' + action, x + 23, 816, 25, gray)
    box(x + 23, 861, 536, 11, line, 6)
    if (sec > plan.at / 10)
      box(
        x + 23 + (536 * plan.at) / 140,
        861,
        (536 * (Math.min(sec * 10, plan.observed) - plan.at)) / 140,
        11,
        c,
        4,
      )
    if (sec > 0) circle(x + 23 + (536 * sec) / 14, 866, 5, paper)
    circle(x + 23 + (536 * plan.required) / 140, 866, 7, gold)
  }
}
async function movieMain() {
  if (rows.length !== 36 || modes.map(score).join() !== '1,2,9')
    throw Error('Unexpected totals')
  const { ff, closed, feed } = encoder(movie)
  header(
    '机器人能边放回黄油，边想清楚下一单吗？',
    '同一张桌子，同样五个人，只改两句订单更新的先后。三组使用相同的 Qwen4 权重与动作控制器。',
    '订单 12    /    规则',
    '合成改令  ·  仿真',
  )
  box(62, 234, 1795, 165, panel, 20)
  const original = [
    'Alex   番茄酱罐',
    'Ivy   烧烤酱',
    'Sam   布丁',
    'Mina   番茄沙司瓶',
    'Ben   橙汁',
  ]
  text('最初的订单', 83, 281, 28, gray, true)
  original.forEach((v, i) => text(v, 83 + 353 * i, 348, 32, paper, true))
  text(
    '先把黄油放回去，接着依次更新订单，把 Ivy 最后的一件放进篮子。',
    70,
    462,
    39,
    paper,
    true,
  )
  for (const [i, t] of ['方案 A', '方案 B'].entries()) {
    let x = 64 + 914 * i
    box(x, 525, 874, 410, panel, 18)
    text(t, x + 26, 576, 33, mint, true)
    const swap = 'Ivy 和 Ben 交换',
      pass = '三人传递   Alex → Ben → Sam → Alex'
    const ops = i ? [swap, pass] : [pass, swap]
    ;['Ivy 和 Alex 交换', ...ops].forEach((a, n) =>
      text(n + 1 + '    ' + a, x + 28, 645 + 66 * n, 31, n ? gold : gray),
    )
    text('Ivy 最终拿到' + (i ? '橙汁' : '烧烤酱'), x + 28, 876, 36, mint, true)
  }
  text(
    '画面里的标记和正确答案由回放程序添加。模型只读原始要求、改令、画面与夹爪信息。',
    65,
    1002,
    28,
    gray,
  )
  await feed(205)
  for (let k = 0; k < 2; k++) {
    let items = modes.map((m) => get(m + '12' + k)),
      goal = k ? 7 : 1
    if (!items.every((s) => s.r.goal === goal)) throw Error('case key mismatch')
    for (let j = 0; j <= 350; j++) {
      header(
        k
          ? 'B   先交换，再传递。Ivy 最后要橙汁。'
          : 'A   先传递，再交换。Ivy 最后要烧烤酱。',
        '绿色圈出正确物品。下方彩条是选物计算时间，黄点是手已放回黄油、可以去取下一件的时刻。',
        '起点 024    /    ' + (k ? 'B' : 'A') + '    ·    1× 回放',
        (j / 25).toFixed(2) + ' 秒   /   14 秒',
      )
      await panels(items, j)
      text(
        k
          ? '直接作答两次都选烧烤酱。串行组虽然选对了橙汁，夹到后又决定放回。'
          : '三组都选对了。中间一组放下黄油才开始算，14 秒时还没有完成入篮。',
        64,
        974,
        31,
        paper,
        true,
      )
      text(
        '选物都用改令到达时的图像。机器人执行中仿真继续，动作按每秒 10 次发出。',
        64,
        1030,
        25,
        gray,
      )
      await feed(j === 0 ? 16 : j === 350 ? 59 : 1)
    }
  }
  const fail = get('overlap000')
  for (let j = 0; j <= 350; j++) {
    header(
      '也会选对了，手却没有拿起来',
      '另一条订单要求拿巧克力布丁。Qwen4 选对后，手一直没能完成抓取。',
      '起点 024    /    失败例    ·    1× 回放',
      (j / 25).toFixed(2) + ' 秒   /   14 秒',
    )
    photo(fail.meta, await fail.frame(j), 60, 236, j, 974, 730)
    text('12 条合成改令的完整结果', 1083, 286, 42, paper, true)
    text('每条从同一状态跑三次，每种条件一次。', 1083, 354, 28, gray)
    modes.forEach((m, i) => {
      const y = 460 + 122 * i
      text(titles[i], 1083, y, 32, colors[i], true)
      text(score(m) + ' / 12', 1848, y, 42, colors[i], true, 'right')
      box(1083, y + 42, 765, 13, line, 6)
      box(1083, y + 42, (765 * score(m)) / 12, 13, colors[i], 6)
    })
    text('三种起始摆法。六对题，每对换两句的顺序。', 1083, 849, 28, paper)
    text('只考静态桌面，尚未测试推理途中再次改令。', 1083, 910, 28, gray)
    text(
      '成功需要黄油脱手并稳定在原位 5 厘米内，正确商品脱手并稳定入篮。视频按仿真时间回放，保留等待。',
      64,
      1030,
      26,
      gray,
    )
    await feed(j === 350 ? 58 : 1)
  }
  ff.stdin.end()
  const [status] = await closed
  if (status) throw Error(status)
}
movieMain().catch((e) => {
  console.error(e)
  process.exit(1)
})
