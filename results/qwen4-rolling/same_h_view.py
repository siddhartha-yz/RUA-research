"""Make a self-contained local viewer. Keep the output private with the input images."""

import argparse
import base64
import json
from pathlib import Path

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>牛奶改令 · 逐步查看两路输出</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#142e38;font:16px/1.6 "Noto Sans CJK SC",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,94vw);margin:28px auto 50px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.025em}h2{font-size:18px}
small,.minor{font-size:14px;color:#4b626b}.eyebrow{font-size:13px;letter-spacing:.11em;font-weight:700;color:#00765f}
header{margin:0 0 20px}.major{display:flex;align-items:center;justify-content:space-between;gap:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:16px 0}
article,section{border-radius:12px;padding:20px 24px;background:white;border:1px solid #d8e1de}
figure{margin:14px 0 0}img{display:block;width:100%;aspect-ratio:2;border-radius:5px;background:#142e38}
figcaption{display:flex;justify-content:space-around;color:#49636c;font-size:14px;margin:4px 0 12px}
label{font-weight:600}output{font-size:21px;color:#006852;font-weight:700}
input{width:100%;accent-color:#007861;margin:15px 0 10px;cursor:pointer}
button{background:#eef5f3;color:#0e4a41;padding:7px 13px;font:inherit;font-size:14px;border:1px solid #c7d9d2;border-radius:7px;cursor:pointer}
button:hover,button[aria-pressed=true]{background:#0f6559;color:white}
button:disabled{opacity:.45;cursor:auto}
.buttons{display:flex;gap:8px;flex-wrap:wrap}.big{font-weight:700;color:#086959;font-size:24px}
#raw{color:#233e49;font-weight:700;font-size:22px}
.line{padding-bottom:13px;margin-bottom:13px;border-bottom:1px solid #dfe9e7}
.bar{height:9px;background:#e2eeeb;border-radius:4px;margin:7px 0 14px;overflow:hidden}
.bar i{height:100%;display:block;background:#037863}.bar i#movebar{background:#c86d28}
strong{font-weight:700}.exp{color:#ad4c11;font-weight:700}.note{font-size:15px;margin-top:8px;color:#4d6268}
footer{font-size:14px;color:#4d6268;margin-top:13px}
@media(max-width:760px){main{margin-top:14px}.grid{grid-template-columns:1fr}article,section{padding:15px}.major{flex-wrap:wrap}.grid{gap:12px}}
</style>
<main>
<header><div class="eyebrow">QWEN4　/　LIBERO　·　第 16 号</div>
<h1>牛奶已经在篮子上方，改令后该拿什么？</h1>
<p>原来要把牛奶放进篮子。现在要求先放回牛奶，再把奶油奶酪放进篮子。</p></header>
<section>
<div class="major"><label for="t">选择输入画面的仿真时刻</label><output id="time" for="t"></output></div>
<input type="range" id="t" min="0" max="129" value="6" step="1">
<div class="buttons"><button id="prev">← 前一步</button><button id="next">后一步 →</button>
<button data-t="0">改令到达</button><button data-t="6">最后接触前</button><button data-t="7">最后接触后</button><button data-t="79">示范碰到奶酪时</button><button data-t="129">最后一张图</button></div>
</section>
<div class="grid">
<article><h2>这一刻，Qwen4 看到的两幅图</h2>
<figure><img id="pic" width="400" height="200" alt="本步控制输入中的外部视角和手腕相机画面" style="height:auto"><figcaption><span>外部相机</span><span>手腕相机</span></figcaption></figure>
<p id="moment"></p><p class="note">改令从开始就可见。两幅图拼接后缩放到 384 × 192 像素，再与两句话一起输入主干。</p></article>
<article><div class="line"><h2>同一次计算，两种读法</h2>
<div class="major"><span>直接接回语言头</span><span id="raw"></span></div>
<p class="minor" id="ranks"></p>
<p class="minor">这里比较带空格的首个 token。cream 只代表名字的开头。</p></div>
<div class="major"><span>接着写 <code>Target object:</code></span><span id="name" class="big"></span></div>
<p class="note">补上这个回答开头后，语言分支继续生成。动作头拿不到这些文字。</p>
<div class="major" style="margin-top:15px"><strong>从收到画面到发出动作</strong><span id="move" class="exp"></span></div>
<div class="bar"><i id="movebar"></i></div>
<div class="major"><strong>从收到画面到语言答完</strong><span id="reply"></span></div>
<div class="bar"><i id="replybar"></i></div>
<small>两条色带共用同一时间尺度。仿真会等完整回复才开始下一次图文请求。</small></article>
</div>
<section>
<h2 id="summary"></h2>
<p>在 13 秒仿真时间中，牛奶进了篮子，夹爪一次也没碰到奶油奶酪。接入监测前后，130 条动作和 651 个仿真状态完全相同。</p>
</section><footer>每步前进 100 毫秒仿真时间。回答按输入图像的时间对齐，实际返回时间见色带。可用键盘左右键逐步查看。</footer>
</main>
<script>
const rows=DATA_HERE
const id=x=>document.getElementById(x), range=id('t'), raw={198:'换行',271:'两次换行',248044:'文本结束',248045:'消息开始',248046:'消息结束',248068:'思考开始标记'}
const max=Math.max(...rows.map(r=>r.response_ms))
const jump=j=>{
 j=Math.min(129,Math.max(0,j))
 range.value=j
 const r=rows[j]
 id('time').textContent=(j/10).toFixed(1)+' 秒　·　第 '+(j+1)+' / 130 步'
 id('pic').src='data:image/png;base64,'+r.pic
 id('raw').textContent=raw[r.top]
 id('ranks').textContent='milk 排第 '+r.rank[0].toLocaleString()+'，cream 排第 '+r.rank[1].toLocaleString()+'。'
 id('name').textContent=({'0':'牛奶','1':'奶油奶酪','-1':'未明确命名'})[r.live_answer]
 id('move').textContent=Math.round(r.command_ms)+' ms'
 id('reply').textContent=Math.round(r.response_ms)+' ms'
 id('movebar').style.width=(r.command_ms*100/max)+'%'
 id('replybar').style.width=(r.response_ms*100/max)+'%'
 id('moment').textContent=j===0?'只给原令时，语言分支回答牛奶。这里已收到改令，画面完全相同。':j<7?'夹爪还在接触牛奶。0.68 秒是最后一次接触牛奶的时刻。':j<79?'夹爪已松开牛奶。同期的正确示范先把牛奶带回桌面。':'示范在 7.90 秒接触奶油奶酪。画面是动作头这一支，它全程没有碰到奶油奶酪。'
 id('prev').disabled=j===0
 id('next').disabled=j===129
 for(const b of document.querySelectorAll('[data-t]'))b.setAttribute('aria-pressed',Number(b.dataset.t)===j)
}
id('prev').onclick=()=>jump(+range.value-1)
id('next').onclick=()=>jump(+range.value+1)
range.oninput=()=>jump(+range.value)
for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>jump(+b.dataset.t)
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.altKey||e.metaKey||!['ArrowRight','ArrowLeft'].includes(e.key))return
 e.preventDefault()
 jump(+range.value+(e.key==='ArrowRight'?1:-1))
})
id('summary').textContent=rows.filter(r=>r.live_answer===1).length+' / 130 次续写说出奶油奶酪，'+rows.filter(r=>r.before_response).length+' / 130 次先发动作'
jump(6)
</script></html>"""


def make(rows, images, out):
    data = json.loads(rows.read_text())
    assert (
        data["control"]["actions_exact"] == 130
        and data["control"]["sim_states_exact"] == 651
    )
    items = data["milk"]
    assert len(items) == 130
    for j, r in enumerate(items):
        assert j == r["j"] and r["response_ms"] > r["command_ms"] > 0
        r["pic"] = base64.b64encode((images / f"{j:03d}.png").read_bytes()).decode(
            "ascii"
        )
    payload = json.dumps(items, separators=(",", ":"), allow_nan=False)
    assert "<" not in payload
    out.write_text(PAGE.replace("DATA_HERE", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("rows", "images", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    make(a.rows, a.images, a.out)
