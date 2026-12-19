// node tail_contrast.cjs DIR RESULT.mp4 POSTER.jpg BUTTER_DIR
// Re-rendered samples of measured states. Captions are specific to runs 004, 008 and 015.
const fs=require('node:fs'),path=require('node:path')
const {spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
const [,,base,out,poster,butter]=process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const records=JSON.parse(fs.readFileSync(path.join(base,'contacts.json')))
records.push(...JSON.parse(fs.readFileSync(path.join(butter,'contacts.json'))))
const W=1600,H=1000,c=createCanvas(W,H),p=c.getContext('2d')
const ink='#f4f8fa',muted='#aec4d8',sea='#7ae1bd',blue='#91caff',gold='#ffc684',bg='#111c28'
function txt(t,x,y,size,color=ink,w=500,align='left',max=1700){
 const font=' "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"'
 p.font=w+' '+size+'px'+font
 if(p.measureText(t).width>max)p.font=w+' '+Math.floor(size*max/p.measureText(t).width)+'px'+font
 p.fillStyle=color;p.textAlign=align;p.textBaseline='middle';p.fillText(t,x,y)
}
function rect(x,y,w,h,col){p.fillStyle=col;p.fillRect(x,y,w,h)}
const cases=[
 {id:4,arm:'full',head:'两次都在桌上，能说明它听懂改令吗？',model:'全程训练',object:'杯',
  prompts:['黄白杯放入微波炉，关门','杯子放在桌上，微波炉保持打开'],
  intro:'从相同物理状态出发，两边都使用同一个模型和同一组动作噪声。',
  late:'两边的杯子都留在桌面，微波炉都开着。只看右边的终点，会高估改令的作用。'},
 {id:8,arm:'early',head:'最后碗在桌上，过程中是怎么放下的？',model:'短窗训练',object:'碗',
  prompts:['把碗放入上层抽屉','把碗放在桌面空处'],
  intro:'观察右侧的手指和碗。画面上方标出当前接触，图下读数是物体相对最终位置的高度。',
  late:'右侧 2.24 秒后手指与碗分离，碗还高出最终位置约 35 厘米，到 2.62 秒才接触桌面。'},
 {id:15,arm:'full',head:'黄油可以改放地面吗？',model:'全程训练',object:'黄油',
  prompts:['把黄油放进篮子','改放在地板的空处'],
  intro:'这是全程组 24 个初态中，唯一同时通过原令和配对改令终态检查的一组。',
  late:'左侧黄油进了篮子，右侧留在地板上。离手时仍高出最终位置约 4.4 厘米。'}
]
function paint(k,run,imgs,j,tail) {
 const info=cases[k],n=run[0].frames.length-1,ms=j*40
 rect(0,0,W,H,bg)
 txt('QWEN4   /   LIBERO      ·      '+String(info.id).padStart(3,'0')+'      /      '+info.model,54,42,23,muted,600)
 txt((k+1)+'    /    3      ·      双分支复核',1546,42,23,muted,600,'right')
 txt(info.head,54,100,41,ink,700)
 txt((tail?'末帧停留':'1× 原速')+'    '+(ms/1000).toFixed(2)+' / '+(n/25).toFixed(2)+' s',1546,100,26,ink,550,'right')
 rect(54,146,1492,3,'#3d5060');rect(54,146,j/n*1492,3,blue)
 for(let side=0;side<2;side++){
   const x=54+side*770,w=722,z=run[side].frames[j],accent=side?sea:blue
   txt((side?'改令　':'原令　')+info.prompts[side],x,194,27,accent,650,'left',w)
   const h=617
   rect(x,231,w,h,'#1e2b38')
   p.drawImage(imgs[side],x+(w-h)/2,231,h,h)
   const pos=[z.grip?'手指':'',z.support?(k===2?'地面':'桌面'):''].filter(Boolean).join('、')
   rect(x,231,w,44,'rgba(8,15,23,.88)')
   txt(info.object+'的接触　'+(pos||(k===2?'未触及手指或地面':'未触及手指或桌面')),x+18,253,21,ink,500,'left',w-32)
   rect(x,802,w,46,'rgba(8,15,23,.9)')
   const mm=z.z_relative_final_mm
   txt('相对末态高度',x+18,825,21,muted)
   txt((mm>0?'+':'')+mm.toFixed(1)+' mm',x+w-18,825,24,accent,600,'right')
 }
 const reveal=ms>=(k===0?4700:k===1?2640:4020)
 txt(reveal?info.late:info.intro,54,901,29,reveal?gold:ink,600,'left',1492)
 txt('同一初态　 ·　 10 Hz 实时执行　 ·　 20 ms 采样接触　 ·　 25 fps 原速重绘　 ·　 后两段另设侧面机位，仅用于回放',54,960,21,muted)
}
async function render(){
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,'-framerate','25','-i','pipe:0',
  '-an','-c:v','libx264','-threads','5','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']})
 const finish=once(ff,'close')
 try {
  for(let k=0;k<cases.length;k++){
   const cfg=cases[k],run=records.filter(r=>r.index===cfg.id).sort((a,b)=>a.branch-b.branch),n=run[0].frames.length-1
   if(run.length!==2||!run.every(r=>r.arm===cfg.arm&&r.frames.length===n+1&&Math.abs(r.wall_ms-n*40)<20&&r.max_schedule_delta_ms<20)) throw Error('Timing mismatch')
   if(k===1&&(run[1].last_hand_ms!==2240||run[1].first_support_ms!==2620))throw Error('The captions require this specific recording')
   if(k===2&&(run[1].last_hand_ms!==3520||run[1].first_support_ms!==3620))throw Error('Changed butter trace')
   for(let j=0;j<=n;j++){
    const imgs=await Promise.all(run.map(r=>loadImage(path.join(k===2?butter:base,String(r.index).padStart(3,'0')+'_'+r.arm+'_'+r.branch,String(j).padStart(4,'0')+'.jpg'))))
    paint(k,run,imgs,j,j===n)
    if(k===2&&j===125)fs.writeFileSync(poster,c.toBuffer('image/jpeg',93))
    const frame=Buffer.from(c.data())
    for(let h=0;h<(j===n?50:1);h++)if(!ff.stdin.write(frame))await once(ff.stdin,'drain')
   }
  }
 }finally{ff.stdin.end()}
 if((await finish)[0]!==0)throw Error('Video encoding error')
}
render().catch(e=>{console.error(e.message);process.exit(1)})
