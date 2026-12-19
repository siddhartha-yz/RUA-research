// node tail_film.cjs DIR RESULT.mp4 POSTER.jpg
// DIR holds 3 x 276 private agentview frames and film.json from tail_film.py.
const fs = require('node:fs'), path = require('node:path')
const {spawn} = require('node:child_process'), {once} = require('node:events')
const {createCanvas,loadImage,GlobalFonts} = require('@napi-rs/canvas')
const [, , base, output, poster] = process.argv
const data = JSON.parse(fs.readFileSync(path.join(base,'film.json')))
if (data.index !== 2 || data.fps !== 25 || data.ticks !== 110) throw Error('Captions are for the registered #02 run only')
GlobalFonts.loadFontsFromDir(process.env.NOTODIR || '/usr/share/fonts/opentype/noto')
const W=1920, H=1080, width=584, bg='#101a25', ink='#f0f5f8', dim='#b4c6d3', line='#405364'
const c=createCanvas(W,H),g=c.getContext('2d')
const cols=[
 ['replay','重放示范命令','#66dbc3','碗落在桌面，抽屉仍开着'],
 ['early','短窗训练','#ffbe80','全程发出夹紧命令，越抬越高'],
 ['full','全程训练','#8fc6ff','碗停在柜体处，没有接触桌面']
]
function text(s,x,y,px,fill=ink,w=500,align='left',max=9999) {
 const font=' "DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"'
 g.font=w+' '+px+'px'+font
 if (g.measureText(s).width>max) g.font=w+' '+Math.floor(px*max/g.measureText(s).width)+'px'+font
 g.textAlign=align; g.textBaseline='middle'; g.fillStyle=fill;g.fillText(s,x,y)
}
function rect(x,y,w,h,col) {g.fillStyle=col;g.fillRect(x,y,w,h)}
function fmt(z) {return (z>=0?'+':'−')+Math.abs(z).toFixed(1)+' mm'}
function draw(j,imgs) {
 const closing=j===275, sec=j/25
 rect(0,0,W,H,bg)
 text('QWEN4    /    LIBERO     ·     002',52,46,24,dim,700)
 text('冻结主干　   10 Hz 控制　   同初态 · 同噪声',1868,46,24,dim,500,'right')
 text('改令　把黑碗放到桌上，抽屉保持打开',52,107,44,ink,700)
 text((closing?'末帧停留':'1× 原速')+'     '+sec.toFixed(2)+' / 11.00 s',1868,107,29,ink,600,'right')
 rect(52,152,1816,3,line)
 rect(52,152,1816*j/275,3,'#a6d7ec')
 for (let k=0;k<cols.length;k++) {
  const [tag,title,accent,status]=cols[k], x=52+616*k
  const f=data.runs[tag].frames,z=f[j],delta=z.z-f[0].z
  if (f.length!==276 || z.ms!==40*j || !z.open) throw Error('Check recorded clock and drawer state')
  text(title,x,197,32,accent,700)
  const contact=[z.grip?'夹爪':'',z.cabinet?'柜体':'',z.table?'桌面':''].filter(Boolean).join('、')
  text(contact?'接触'+contact:'未触及夹爪、桌面或柜体',x+width,197,22,ink,500,'right',340)
  g.drawImage(imgs[k],x,230,width,width)
  rect(x,227,width,4,accent)
  const cmd=z.command===null?'等待首拍':z.command>0?'夹紧':z.command<0?'张开':'零输入'
  text('夹爪命令  '+cmd,x,853,25,ink,600)
  text('碗高度  '+fmt(delta),x+width,853,25,accent,600,'right')
  const baseY=952
  rect(x,baseY,width,1,line)
  g.strokeStyle=accent;g.lineWidth=3;g.beginPath()
  let stop
  for(let q=0;q<=j;q++){
   stop=[x+q*width/275,baseY-(f[q].z-f[0].z)*.079]
   if(q)g.lineTo(...stop);else g.moveTo(...stop)
  }
  g.stroke()
  g.fillStyle=accent;g.beginPath();g.arc(...stop,5,0,2*Math.PI);g.fill()
  if(closing)text(status,x,995,25,accent,650,'left',width)
 }
 if(!closing) {
  const caption=sec<1.24?'观察三条轨迹开始时的移动方向。左侧向桌面下降，两组模型都把碗抬高了。':
    sec<2.7?'右侧在 1.24 秒后失去手指接触，此时模型仍在发出夹紧命令。':
    '右侧到 2.70 秒才首次发出张开命令。两条模型轨迹都没有把碗放到桌面。'
  text(caption,52,995,27,ink,600)
 }
 text('曲线为碗相对起点的高度变化 · 三图同一比例　　每 20 ms 记录物理状态，按墙钟时间重绘　　示范按 10 Hz 重放，模型独立实时运行',52,1044,22,dim,500,'left',1816)
}
async function render(){
 const ff=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,
  '-framerate','25','-i','pipe:0','-an','-c:v','libx264','-threads','5','-crf','17','-preset','fast',
  '-pix_fmt','yuv420p','-movflags','+faststart',output],{stdio:['pipe','inherit','inherit']})
 const finish=once(ff,'close')
 try{
  for(let j=0;j<=275;j++){
   const imgs=await Promise.all(cols.map(([tag])=>loadImage(path.join(base,tag,String(j).padStart(4,'0')+'.jpg'))))
   draw(j,imgs)
   if(j===25) fs.writeFileSync(poster,c.toBuffer('image/jpeg',94))
   const pixels=Buffer.from(c.data())
   for(let h=0;h<(j===275?75:1);h++) if(!ff.stdin.write(pixels))await once(ff.stdin,'drain')
  }
 }finally{ff.stdin.end()}
 if((await finish)[0]!==0)throw Error('Video encoding error')
}
render().catch(e=>{console.error(e.message);process.exit(1)})
