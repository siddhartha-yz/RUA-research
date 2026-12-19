// Standalone offline viewer. This embeds private, local images. Do not publish its output.
// node observer_view.cjs FRAME_DIR CURVE_JSON EVENT_JSON HTML_OUT
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const [,,dir,curve,events,out]=process.argv
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'))
const data=read(curve), physical=read(events)
const titles=['原版改令','换一种说法','删掉原令']
const prompts=['原令要求放篮子，随后改成放到地板上的空处。','原令要求放篮子，随后要求把黄油放在地板上。','接管后只要求把黄油放在地板上。此前的动作历史仍保留。']
const items=['recorded','direct','alone_direct'].map((name,i)=>{
 const row=physical.find(r=>r.name===name)
 const list=data.filter(x=>x.name===name)
 assert.equal(list.length,60)
 assert.equal(row.new,i===0)
 assert.equal(row.native,i!==0)
 assert.equal(row.first_open,i===0?33:10)
 const frames=list.map((r,j)=>{
   assert.equal(r.tick,j)
   assert.ok(Number.isFinite(r.observed)&&Number.isFinite(r.keep))
   return fs.readFileSync(path.join(dir,name,String(j).padStart(3,'0')+'.png')).toString('base64')
 })
 return {name,title:titles[i],prompt:prompts[i],list,frames,op:row.first_open,release:row.contacts.last_hand_ms,end:row.new?'地面':'篮里'}
})
const render=`<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>松手前，语言还倾向地面吗？</title>
<style>
:root{--ink:#112e35;--sea:#006a5c;--muted:#526971;--rule:#d7e0de;--ochre:#a24718;--bg:#f3f6f3;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box} body{margin:0;background:var(--bg);font:16px/1.7 system-ui,"Noto Sans CJK SC",sans-serif;color:var(--ink)}
main{width:min(1180px,94%);margin:24px auto 52px}
header,.toolbar,.key,.tagline,.tabs,.stats,.timing{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font:600 13px/1.8 var(--mono);letter-spacing:.05em;border-bottom:1px solid var(--rule);padding-bottom:13px;color:var(--sea)}
h1{font-family:"Noto Serif CJK SC",serif;font-size:clamp(26px,3.2vw,41px);line-height:1.3;margin:24px 0 10px}
h2{font-size:19px;margin:0 0 7px}p{margin:0 0 10px}small,.hint{font-size:14px;color:var(--muted)}
.toolbar{margin:22px 0 13px}.tabs{gap:4px;border:1px solid var(--rule);border-radius:10px;padding:4px;background:#fff}
button{font:inherit;cursor:pointer;background:white;border:1px solid var(--rule);padding:7px 13px;color:var(--ink);border-radius:7px;font-weight:550}
button:hover{background:#eff6f1}button:focus-visible,input:focus-visible{outline:3px solid #eb9747;outline-offset:3px}
.tabs button{border:none;background:transparent}button#play,.tabs [aria-pressed=true]{color:white;background:var(--sea)}
#prompt{font-weight:550;min-height:28px;margin:0 0 20px}.panes{border:1px solid var(--rule);border-radius:14px;overflow:hidden;background:#fff}
.pair{display:grid;grid-template-columns:42fr 58fr;gap:22px;padding:22px}
.left,.right{min-width:0}.camera{display:block;width:100%;height:auto;aspect-ratio:2;object-fit:contain;background:#192122;border-radius:6px}
.tagline{font-size:13px;color:var(--muted);margin:5px 0 12px}
.readout{border-left:3px solid var(--sea);background:#eff7f3;padding:10px 13px;font-size:15px}
#format{font:600 14px var(--mono)}
.key{justify-content:start;font-size:13px;color:var(--muted);gap:15px}
.key span:before{content:"";display:inline-block;width:21px;vertical-align:middle;margin-right:6px;border-top:3px solid var(--sea)}
.key span+span:before{border-top:2px dashed #7b8996}
.key span+span+span:before{width:8px;height:14px;border-top:none;border-left:2px dashed var(--ochre)}
#plot{width:100%;display:block;overflow:visible;margin-top:6px;cursor:crosshair;touch-action:pan-y}
.stats{justify-content:start;gap:18px;align-items:baseline;font-size:14px}#score{font-weight:700;font-size:21px;color:var(--sea)}#other,#t,#slot,#atopen{font-variant-numeric:tabular-nums}
.controls{border-top:1px solid var(--rule);padding:16px 22px;background:#fbfdfb}
.timing{margin-bottom:7px}#t{font-weight:650;font-size:21px}#mark{color:var(--ochre);font-size:15px;font-weight:600}
input{width:100%;accent-color:var(--sea);cursor:ew-resize}
.buttons{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px}.buttons button{font-size:14px;padding:6px 12px}
#keys{margin-left:auto;color:var(--muted);font-size:13px}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin:26px 0}
.notes p{font-size:15px;color:#405a5d}
footer{border-top:1px solid var(--rule);padding-top:14px;color:var(--muted);font-size:13px}
@media(max-width:860px){main{max-width:640px}.pair,.notes{grid-template-columns:1fr}.pair{padding:15px;gap:16px}.controls{padding:16px}.buttons button{padding:6px 7px;font-size:13px}#keys{display:none}.key{gap:9px}#score{font-size:18px}.stats{gap:8px}.notes{gap:12px}}
@media(max-width:500px){#ending{font-size:13px}body{font-size:15px}.tabs button{font-size:14px;padding:7px 9px}header{gap:2px;font-size:12px}.timing{gap:4px}.tabs{width:100%;justify-content:space-around}.key{font-size:12px}.key span:before{width:15px}h1{font-size:26px}.pair{padding:12px}}
</style></head><body><main>
<header><span>QWEN4　/　LIBERO　·　第 15 号黄油</span><span>离线复核　·　每拍 100 ms 仿真时间</span></header>
<h1>松手前，语言还倾向地面吗？</h1>
<p>切换指令或拖动时间轴，核对机械臂执行每条动作之前看到的画面。三条轨迹都从同一状态接管。</p>
<div class="toolbar"><div class="tabs" aria-label="黄油任务输入"><button data-mode="0">A　原版改令</button><button data-mode="1">B　换一种说法</button><button data-mode="2">C　删掉原令</button></div><div id="ending"></div></div>
<p id="prompt"></p>
<div class="panes"><div class="pair"><section class="left"><h2>控制器的实际输入</h2>
<img class="camera" id="frame" width="400" height="200" alt="黄油任务的外部视角及腕部相机"><div class="tagline"><span>左　外部视角</span><span>右　腕部视角</span></div>
<div class="readout">消息末尾直接预测的首选词元　<span id="format"></span></div></section>
<section class="right"><h2>补上回答开头后，哪个词分数更高？</h2>
<div class="key"><span>本次指令</span><span>同图只给篮子原令</span><span>首次命令张开</span></div>
<svg id="plot" viewBox="0 0 624 238" role="img" aria-label="逐拍地面减篮子的对数概率差，横轴为时间"></svg>
<div class="stats"><b id="score"></b><span id="other"></span></div><p class="hint">零线以上偏向地面，以下偏向篮子。仅比较这两个词。</p>
</section></div>
<div class="controls"><div class="timing"><span id="t"></span><span id="mark"></span><span id="slot"></span></div>
<input id="tick" aria-label="查看第几拍" type="range" min="0" max="59" value="0" step="1">
<div class="buttons"><button id="play">播放</button><button id="back">上一拍</button><button id="ahead">下一拍</button><button id="before">张开前一拍</button><button id="atopen">首次张开</button><span id="keys">方向键逐拍查看，空格播放</span></div></div></div>
<div class="notes"><section><h2>两种读法</h2><p>左侧把动作头同时收到的序列末向量乘上词表矩阵。这个位置位于用户消息结尾，常见输出是对话分隔符。右侧在独立语言服务上加了助手起始格式和 <code>Destination:</code>，画出 “ floor” 与 “ basket” 的对数概率差。即使其中一个词占优，也可能有第三个词更常出现。</p></section>
<section><h2>怎样看时间</h2><p>图像对应命令执行前。张开命令与手指离开物体有时间差。虚线只换了语言，每拍都使用当前实际轨迹的图，不能当成单独跑出的篮子轨迹。控制时允许仿真等待计算，语言观察来自事后重放，不参与决策。</p></section></div>
<footer>同一模拟初态、一组动作噪声、三种指令。180 组输入的像素摘要和本体状态都与控制时一致。本页含本地仿真画面，仅供离线检查。</footer>
</main><script>
const entries=$$DATA$$

const $=q=>document.querySelector(q)
const tabs=Array.from(document.querySelectorAll('[data-mode]'))
const labels={198:'换行',248044:'文本结束',248045:'消息开始',248046:'消息结束',248068:'思考开始',5237:'Current'}
const sign=n=>n>0?'+'+n.toFixed(2):n.toFixed(2).replace('-','−')
let mode=1,j=9,timer=0
const plot=$('#plot')
const x=t=>48+t*555/59,y=v=>20+(7-v)*179/19
function line(x1,y1,x2,y2,c,w=1,dash='none'){
 return '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>'
}
function dot(xx,yy,c) {
 return '<circle cx="'+xx+'" cy="'+yy+'" r="5.8" fill="'+c+'" stroke="#fff" stroke-width="2"/>'
}
function label(xx,yy,s,anchor='middle'){
 return '<text x="'+xx+'" y="'+yy+'" fill="#516572" text-anchor="'+anchor+'" font-family="system-ui" font-size="15">'+s+'</text>'
}
function draw(item,r){
 let z=''
 for(const v of [6,3,0,-3,-6,-9,-12]){
  z+=line(48,y(v),603,y(v),v===0?'#65867b':'#e0e7e6',v===0?1.5:1)
  z+=label(38,y(v)+5,(v>0?'+':'')+v,'end')
 }
 for(const t of [0,10,20,30,40,50,59]){
  z+=label(x(t),225,(t/10)+' s')
 }
 const ox=x(item.op)
 z+=line(ox,12,ox,202,'#a24718',2,'4 4')
 for (const key of ['keep','observed']){
  const style=key==='keep'?'stroke="#737f8d" stroke-width="2.4" stroke-dasharray="6 4"':'stroke="#006a5c" stroke-width="3"'
  z+='<polyline fill="none" '+style+' stroke-linejoin="round" points="'+item.list.map(a=>x(a.tick)+','+y(a[key])).join(' ')+'"/>'
 }
 z+=line(x(j),10,x(j),202,'#123a41',1.4)
 z+=dot(x(j),y(r.observed),'#006a5c')+dot(x(j),y(r.keep),'#737f8d')
 plot.innerHTML=z
}
function stop(){
 if(timer) clearInterval(timer)
 timer=0
 $('#play').textContent='播放'
}
function show(t){
 j=Math.max(0,Math.min(59,Math.round(t)))
 const item=entries[mode],r=item.list[j]
 $('#frame').src='data:image/png;base64,'+item.frames[j]
 $('#format').textContent=labels[r.raw]||('token '+r.raw)
 $('#score').textContent='本次 '+sign(r.observed)
 $('#other').textContent='只给原令 '+sign(r.keep)
 $('#t').textContent=(j/10).toFixed(1)+' 秒'
 $('#slot').textContent='第 '+j+' 拍 / 0–59'
 $('#tick').value=j
 $('#mark').textContent=j===item.op?'首次下达张开命令':j===item.op-1?'张开命令前一拍':j<item.op?'距张开命令 '+((item.op-j)/10).toFixed(1)+' 秒':j*100<=item.release?'已命令张开，仍可能接触':'已过最后接触时刻'
 draw(item,r)
}
function select(n){
 stop()
 mode=n
 const item=entries[mode]
 tabs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===mode)))
 $('#ending').textContent='终态在'+item.end+'　·　命令张开 '+(item.op/10).toFixed(1)+' s　·　最后接触 '+(item.release/1000).toFixed(2)+' s'
 $('#prompt').textContent=item.prompt
 show(j)
}
function step(t){stop();show(t)}
function play(){
 if(timer){stop();return}
 if(j===59) show(0)
 $('#play').textContent='暂停'
 timer=setInterval(()=>{show(j+1);if(j===59) stop()},100)
}
tabs.forEach((b,i)=>b.onclick=()=>select(i))
$('#tick').oninput=e=>step(+e.target.value)
$('#back').onclick=()=>step(j-1)
$('#ahead').onclick=()=>step(j+1)
$('#atopen').onclick=()=>step(entries[mode].op)
$('#before').onclick=()=>step(entries[mode].op-1)
$('#play').onclick=play
plot.onclick=e=>{
 const rect=plot.getBoundingClientRect()
 step(((e.clientX-rect.left)*624/rect.width-48)*59/555)
}
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey)return
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play()}
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();step(j+(e.key==='ArrowRight'?1:-1))}
})
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
select(1)
</script></body></html>`
fs.writeFileSync(out,render.replace('$$DATA$$',()=>JSON.stringify(items).replaceAll('<','\\u003c')))
