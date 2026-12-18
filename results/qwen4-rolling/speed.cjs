// Native simulation states and observed camera / control times. No interpolated positions.
const fs = require('node:fs'),path=require('node:path'),{spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const get=f=>JSON.parse(fs.readFileSync(path.join(process.env.REPORT_DIR || __dirname,f+'.json'))).outcomes
const old=get('live'),fast=get('fast')
const trials=[['frames','repair_retain',old['repair/retain'],'原版','#9daeca'],['frames2','repair_retain',fast['repair/retain'],'图文提速','#7bc5ef'],['frames2','repair_retain+late',fast['repair/retain+late'],'再允许截止前改写','#5ce2bd']]
const cases=[
  [17,'放回牛奶，改拿奶油奶酪','右侧更早移开牛奶，但 1 秒内还未拿到奶酪。'],
  [21,'放回手里的黑碗，改把另一个黑碗放到盘子上','中、右两组都赶上第一拍，后续仍会收到不同时间的画面。'],
  [2,'黑碗放到桌上，保持抽屉打开','反例　右侧最早更新，却比原版更偏离改令示范。']
]
const W=1920,H=1080,c=createCanvas(W,H),p=c.getContext('2d')
const ink='#eef6fc',light='#9eb1c7',sea='#5ce2bd',bg='#0b141f',rust='#ffb283'
function txt(s,x,y,sz,color=ink,weight=500,align='left',max=W){
 const font=' "DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"'
 p.textAlign=align;p.textBaseline='middle';p.fillStyle=color;p.font=weight+' '+sz+'px'+font
 const width=p.measureText(s).width
 if(width>max)p.font=weight+' '+Math.floor(sz*max/width)+'px'+font
 p.fillText(s,x,y)
}
function box(x,y,w,h,col){p.fillStyle=col;p.fillRect(x,y,w,h)}
function dot(x,y,r,col){p.fillStyle=col;p.beginPath();p.arc(x,y,r,0,Math.PI*2);p.fill()}
function draw(n,img,j,part){
 const [id,title,comment]=cases[n],ms=j*20
 box(0,0,W,H,bg)
 txt('QWEN4    /    LIBERO',56,40,24,sea,700)
 txt('单卡仿真　·　同一初态　·　同一动作头　·　相同改令与随机噪声',393,40,23,light)
 txt('0'+(n+1)+'    /    03       #'+String(id).padStart(3,'0'),1864,40,24,light,600,'right')
 txt(title,56,104,43,ink,700,'left',1450)
 txt(['改令到达  ·  起点','1×　原速','0.25×　慢放','一秒末　定格'][part],1864,104,33,part===2?rust:ink,700,'right')
 for(const [b,[folder,tag,json,name,color]] of trials.entries()){
    const z=json.scenes[id], x=56+b*612,w=584,v=z.first_ms[1],ready=z.feature_ms[1],end=part===3
    box(x,152,w,4,color)
    txt(name,x,191,30,color,700,'left',334)
    txt(v.toFixed(1)+' ms',x+w,191,34,ink,700,'right')
    p.drawImage(img[b][j],x,228,w,w)
    box(x,764,w,48,'rgba(7,15,25,0.89)')
    const msg=ms<v?(ms<ready?'沿用旧条件':'已读图，等待控制边界'):'已使用改令'
    dot(x+20,788,6,ms<v?light:color)
    txt(end?'末端距改令示范':msg,x+40,788,22,(ms>=v||end)?ink:light,600)
    txt(end?Math.round(z.switch_final_mm)+' mm':'图文就绪  '+ready.toFixed(1)+' ms',x+w-15,788,22,end?color:ink,600,'right')
    const tw=w-8,ox=x+4
    box(ox,850,tw,5,'#354a60')
    box(ox,850,tw*ms/1000,5,ms<v?light:color)
    for(let q=0;q<=10;q++)box(ox+q*tw/10-1.5,845,3,15,q*100<=ms?ink:'#536d84')
    const ex=ox+v*tw/1000
    box(ex-2,836,4,31,color)
    dot(ox+tw*ms/1000,852,8,ink)
    txt('0',ox,883,19,light)
    txt('使用改令',ex+4,883,19,color,600)
    txt('1,000 ms',x+w,883,19,light,500,'right')
 }
 box(56,917,1808,1,'#334354')
 txt(part===3?comment:part===0?'三侧同时收到同一条改令。观察夹爪何时开始走出不同轨迹。':'上方数值是从看到新画面和完整转写，到首次使用改令执行动作的墙钟时间。',56,961,30,part===3&&id===2?rust:ink,600,'left',1620)
 txt(ms+' ms',1864,961,30,sea,700,'right')
 txt('按仿真状态每 20 ms 回放　 /　默认图像缓存　 /　仅展示一秒响应，位置误差越小表示越接近示范',56,1027,23,light)
}
async function run(){
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pixel_format','rgba','-video_size',W+'x'+H,'-framerate','50','-i','pipe:0','-an','-c:v','libx264','-threads','6','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',process.argv[2]],{stdio:['pipe','inherit','inherit']})
 const done=once(ff,'close')
 for(const [n,[id]]of cases.entries()){
  const imgs=[[],[],[]]
  for(const [b,[folder,tag]]of trials.entries())for(let j=0;j<=50;j++)imgs[b].push(await loadImage(path.join(folder,String(id).padStart(3,'0')+'_'+tag+'_1',String(j).padStart(3,'0')+'.jpg')))
  async function send(j,part,times){
   draw(n,imgs,j,part)
   if((part===3 || part===2&&j===10)&&n===0)fs.writeFileSync(part===3?'speed-end.jpg':'speed-mid.jpg',c.toBuffer('image/jpeg',92))
   const data=Buffer.from(c.data())
   for(let k=0;k<times;k++)if(!ff.stdin.write(data))await once(ff.stdin,'drain')
  }
  await send(0,0,92)
  for(let j=0;j<50;j++)await send(j,1,1)
  await send(50,1,14)
  for(let j=0;j<50;j++)await send(j,2,4)
  await send(50,3,145)
  imgs.length=0
  if(global.gc)global.gc()
  console.log(id)
 }
 ff.stdin.end()
 if((await done)[0]!==0)throw Error('ffmpeg failed')
}
run().catch(e=>{console.error(e.message);process.exit(1)})
