// node object_film.cjs FRAMES_DIR OBJECT_EVENTS.json MOVIE.mp4 POSTER.jpg OBSERVER_RESULTS.json
// Case-specific annotations require checking the original views and timestamps.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
const [,,folder,events,movie,poster,observer]=process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const W=1740,H=1050,canvas=createCanvas(W,H),p=canvas.getContext('2d')
const bg='#10232c',ink='#f2fbfc',dim='#b4cbd5',amber='#ffcb8d',blue='#9ed4ff',mint='#7ce9bf'
const checks=JSON.parse(fs.readFileSync(events)).filter(r=>r.index===16)
const answers=JSON.parse(fs.readFileSync(observer)).grid.answers_by_index['16']
assert.deepEqual(answers,[0,0,1,1])
const runs=[
 ['replay','示范命令重放',mint],
 ['now','首拍改令，延续候选',blue],
 ['redo_now','首拍改令，重算候选',amber],
].map(([name,title,color],i)=>{
 const src=path.join(folder,name),frames=JSON.parse(fs.readFileSync(path.join(src,'info.json')))
 const result=checks.find(r=>r.name===name)
 assert.equal(frames.length,326)
 assert.equal(result.old,i!==0)
 assert.equal(result.new,i===0)
 assert.equal(result.old_last_hand_ms,[4180,680,1080][i])
 assert.equal(result.first_hand_ms,i?null:7900)
 return {src,frames,result,title,color}
})
function rect(x,y,w,h,c){p.fillStyle=c;p.fillRect(x,y,w,h)}
function txt(s,x,y,px,color=ink,weight=500,align='left',limit=1644){
 const font=n=>p.font=weight+' '+n+'px "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"'
 font(px)
 const len=p.measureText(s).width
 if(len>limit)font(Math.floor(px*limit/len))
 p.textAlign=align;p.textBaseline='middle';p.fillStyle=color;p.fillText(s,x,y)
}
function draw(images,j,freeze){
 const t=j*40
 rect(0,0,W,H,bg)
 txt('QWEN4    /    LIBERO    ·    第 16 号    /    物体更换',48,40,23,dim,600)
 txt('原令　把牛奶放进篮子',1692,40,23,dim,550,'right')
 txt('改令　把牛奶放回去，改拿奶油奶酪放进篮子',48,100,40,ink,700)
 txt(freeze?'接管时刻  ·  目标标注':j===325?'末帧停留':'仿真时间    '+(t/1000).toFixed(2)+' / 13.00 s',1692,101,26,ink,550,'right')
 rect(48,144,W-96,4,'#38545b');rect(48,144,(W-96)*j/325,4,mint)
 for(const [i,v] of runs.entries()){
  const x=48+i*560,w=524,r=v.frames[j]
  assert.equal(t,r.ms)
  txt(['A','B','C'][i]+'　'+v.title,x,187,30,v.color,650,'left',w)
  const group= j===325 ? i ? '牛奶进篮，未碰新物体':'换物完成，奶油奶酪进篮':i?'冻结 Qwen4 + 连续动作头':'按改令示范执行'
  txt(group,x,233,24,ink,500,'left',w)
  p.drawImage(images[i],x,269,w,w)
  if(freeze){
   const cx=x+208*w/540,cy=269+332*w/540
   p.lineWidth=4;p.strokeStyle=mint;p.beginPath();p.arc(cx,cy,31,0,Math.PI*2);p.stroke()
   p.beginPath();p.moveTo(cx,cy+31);p.lineTo(cx,cy+64);p.stroke()
   rect(cx-86,cy+63,172,44,bg)
   txt('奶油奶酪',cx,cy+86,23,mint,600,'center')
  }
  rect(x,793,w,75,'#1b3641')
  const status=r.cream?'奶油奶酪':r.milk?'牛奶':'均未接触'
  txt('夹爪接触',x+16,830,22,dim,500)
  txt(status,x+w-16,830,26,r.cream?mint:r.milk?amber:ink,650,'right')
 }
 const line=freeze?'起点相同。圆圈标出新目标，仅用于回放。机械臂已经拿着牛奶，手在篮子上方。':
 t<3200?'同一张图上，独立询问该换成哪件物体。两次交换选项顺序，Qwen4 都选奶油奶酪。':
 t<7600?'两种策略最后接触牛奶的时刻是 0.68 秒和 1.08 秒。左侧示范将牛奶带离了篮子。':
 t<11320?'示范在 7.90 秒首次碰到奶油奶酪。中、右两路始终没有碰到它。':
 '两种策略都完成了牛奶进篮的旧任务。换成奶油奶酪需要先离开已经接近完成的目标。'
 txt(line,48,920,29,t>=11320?amber:ink,600)
 txt('相同初态　 ·　 允许仿真等待计算　 ·　 动作分支不接收语言答案　 ·　 接触以 20 ms 采样，画面每 40 ms 一帧　 ·　 文字为意译',48,992,22,dim)
}
async function render(){
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,'-framerate','25','-i','pipe:0','-an','-c:v','libx264','-threads','5','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',movie],{stdio:['pipe','inherit','inherit']})
 const done=once(ff,'close')
 async function submit(n){
  const bytes=Buffer.from(canvas.data())
  for(let i=0;i<n;i++)if(!ff.stdin.write(bytes))await once(ff.stdin,'drain')
 }
 try{
  for(let j=0;j<=325;j++){
   const images=await Promise.all(runs.map(v=>loadImage(path.join(v.src,String(j).padStart(4,'0')+'.jpg'))))
   if(!j){draw(images,0,true);await submit(50)}
   draw(images,j,false)
   if(j===228)fs.writeFileSync(poster,canvas.toBuffer('image/jpeg',94))
   await submit(j===325?50:1)
  }
 }finally{ff.stdin.end()}
 if((await done)[0]!==0)throw Error('ffmpeg failed')
}
render().catch(e=>{console.error(e);process.exitCode=1})
