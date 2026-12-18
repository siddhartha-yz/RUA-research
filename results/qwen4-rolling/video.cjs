// Compose the measured comparison. Requires ffmpeg, @napi-rs/canvas, Noto Sans CJK.
// Run from a directory containing frames/ and the three selected cases in film.json.
const fs = require("node:fs"), { spawn } = require("node:child_process"), {once} = require("node:events")
const {createCanvas,loadImage,GlobalFonts} = require("@napi-rs/canvas")
GlobalFonts.loadFontsFromDir(process.env.NOTODIR || '/usr/share/fonts/opentype/noto')
const examples = JSON.parse(fs.readFileSync('film.json'))
const names = {
  17:['把牛奶放进篮子','把牛奶放回去，改拿奶油奶酪','方向改变了，但还没有拿到新物体'],
  21:['把炉子上的黑碗放到盘子上','把碗放回去，改拿另一个黑碗放到盘子上','两侧夹爪的动作不同，还需观察后续抓取'],
  2:['把黑碗放进下层抽屉，再关上抽屉','把黑碗放到桌面上，抽屉保持打开','反例  /  动作明显改变，末端却更接近原示范']
}
const W=1440,H=1080,fr=50
const canvas = createCanvas(W,H), p=canvas.getContext("2d")
const strip=(x,y,w,h,c)=>{p.fillStyle=c;p.fillRect(x,y,w,h)}
const cyan='#65e1d2', gold='#ffbf76', ink='#eff5fc', grey='#a4b6c7', bg='#0b121c', dim='#344557'
function txt(s,x,y,size,color=ink,weight=500,align='left',maxW=W){
  p.textBaseline='middle'
  p.textAlign=align
  p.fillStyle=color
  p.font=weight+' '+size+'px "DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"'
  if (p.measureText(s).width>maxW) p.font=weight+' '+Math.floor(size*maxW/p.measureText(s).width)+'px "DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"'
  p.fillText(s,x,y)
}
function draw(o,n,im,j,part){
  const t=j*20, note=names[o.i], end=part===3
  strip(0,0,W,H,bg)
  txt('QWEN4   /   LIBERO',60,34,20,cyan,700)
  txt('冻结主干   +   滚动动作头      ·      单卡仿真      ·      10 Hz',325,34,20,grey)
  txt('0'+(n+1)+'   /   03      #'+String(o.i).padStart(3,'0'),1380,34,20,grey,600,'right')
  txt('指令改变后的一秒',60,88,42,ink,700)
  txt(['同一起点  ·  右侧收到改令','1×  原速','0.25×  慢放','1 秒末  ·  定格对照'][part],1380,87,29,part===2?gold:ink,700,'right')
  for(let b=0;b<2;b++){
    const x=60+b*680, color=b?gold:cyan
    strip(x,134,640,3,color)
    txt(b?'改令':'原令',x,169,24,color,700)
    txt(note[b],x+74,168,27,ink,600,'left',566)
    p.drawImage(im[b][j],x,202,640,640)
    const show=t>=o.h[b], ready=t>=o.t[b], colorNow=ready?color:grey
    strip(x,806,640,36,'rgba(6,13,22,0.89)')
    txt(ready?(b?'已按新条件出动作':'已按新画面出动作'):(show?'新特征就绪，等待调度':'沿用之前的动作条件'),x+14,824,19,colorNow,600)
    txt((b?'改令':'新帧')+'进入控制   '+o.t[b]+' ms',x+626,824,18,ink,500,'right')
  }
  const x1=65,x2=1375,w=x2-x1
  strip(x1,883,w,4,dim)
  strip(x1,883,w*t/1000,4,ink)
  for(let k=0;k<=10;k++)strip(x1+w*k/10-1.5,878,3,14,k*100<=t?ink:'#63809c')
  for(const [ms,label,cl,align,dy] of [[0,'0 ms',grey,'left',24],[o.h[1],'特征就绪  '+o.h[1]+' ms',grey,'right',24],[o.t[1],'新条件进入控制  '+o.t[1]+' ms',gold,'left',24],[1000,'1,000 ms',grey,'right',24]]){
    let x=x1+w*ms/1000
    strip(x-2,873,4,24,cl)
    txt(label,x+(align==='right'?-3:3),885+dy+6,18,cl,500,align)
  }
  p.beginPath();p.arc(x1+w*t/1000,885,8,0,Math.PI*2);p.fillStyle=ink;p.fill()
  if(end){
    txt(note[2],60,966,31,o.i===2?'#ff9e8f':ink,700)
    txt('右侧末端距改令示范  '+o.towards+' mm    /    距原示范  '+o.old+' mm',60,1019,24,grey)
  }else{
    txt(part===0?'两侧从同一物理状态出发，使用相同的动作头和随机噪声':'右侧先收到新指令和画面，动作头在下一次可用的控制周期更新',60,966,27,ink,600,'left',985)
    txt('真实仿真状态回放    /    计时从完整转写和画面可用开始    /    仅展示短时反应',60,1019,22,grey)
  }
  txt('两侧末端间距',1380,955,20,grey,500,'right')
  txt((j<5?'0':o.curve[Math.floor(j/5)-1])+' mm',1380,1005,41,end?gold:ink,700,'right')
}
async function run(){
  const filename=process.argv[2]
  const ff=spawn('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgba','-video_size',W+'x'+H,'-framerate',String(fr),'-i','pipe:0','-an','-c:v','libx264','-threads','5','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',filename],{stdio:['pipe','inherit','inherit']})
  const done=once(ff,'close')
  for (const [n,o] of examples.entries()) {
    let imgs=[[],[]]
    for(let b of [0,1]) for(let j=0;j<=50;j++){
      let name='frames/'+String(o.i).padStart(3,'0')+'_repair_retain_'+b+'/'+String(j).padStart(3,'0')+'.jpg'
      imgs[b].push(await loadImage(name))
    }
    async function send(j,part,r){
      draw(o,n,imgs,j,part)
      if((part===3||part===2&&j===23)&&n===0)fs.writeFileSync(part===3?'end.png':'mid.png',canvas.toBuffer('image/png'))
      const data=Buffer.from(canvas.data())
      for(let k=0;k<r;k++)if(!ff.stdin.write(data))await once(ff.stdin,'drain')
    }
    await send(0,0,90)
    for(let j=0;j<50;j++)await send(j,1,1)
    await send(50,1,15)
    for(let j=0;j<50;j++)await send(j,2,4)
    await send(50,3,130)
    console.log('rendered',o.i)
    imgs=null
    if(global.gc)global.gc()
  }
  ff.stdin.end()
  const [status]=await done
  if(status!==0)throw Error('ffmpeg: '+status)
}
run().catch(err=>{console.error(err);process.exit(1)})
