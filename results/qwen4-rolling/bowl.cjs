// Run inside the directory that holds bowl.json and bowl_frames.
const fs=require('node:fs'), path=require('node:path'),{spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const data=JSON.parse(fs.readFileSync('bowl.json'))
const W=1920,H=1080,c=createCanvas(W,H),p=c.getContext('2d')
const ink='#eff5f8',muted='#adbed1',sea='#55dfbc',blue='#86c9ff',rust='#ffb080',bg='#0b141f'
function txt(s,x,y,sz,color=ink,weight=500,align='left',max=W){
 const font=' "DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"'
 p.textAlign=align;p.textBaseline='middle';p.fillStyle=color;p.font=weight+' '+sz+'px'+font
 if(p.measureText(s).width>max)p.font=weight+' '+Math.floor(sz*max/p.measureText(s).width)+'px'+font
 p.fillText(s,x,y)
}
function box(x,y,w,h,col){p.fillStyle=col;p.fillRect(x,y,w,h)}
function dot(x,y,r,col){p.fillStyle=col;p.beginPath();p.arc(x,y,r,0,Math.PI*2);p.fill()}
const pages=[
 ['专家动作也会掉碗吗？','完全相同的十条专家命令，唯一差别是接管时是否恢复夹爪控制器。','只恢复夹爪状态，专家就能拿稳黑碗，向桌面下放。',
  ['expert_reset','原接管方式',rust],['expert_history','恢复夹爪状态',sea]],
 ['重放原视频里动作头发出的十条命令','两侧都使用之前录下的模型动作，不再推理。第一拍就是夹紧。','原动作在右侧没有掉碗，但越抬越高。两边夹爪指令始终相同。',
  ['recorded_reset','原接管方式',rust],['recorded_history','恢复夹爪状态',sea]],
 ['修复后，重新让 Qwen4 看图控制','两边都已恢复夹爪。左侧回放专家，右侧实时读新图，重新预测每一步。','仍然没有放对。专家向桌面下放，模型却把黑碗抬了起来。',
  ['expert_history','专家动作',sea],['repair_retain+late','Qwen4 闭环',blue]]
]
const signed=x=>(x>=0?'+':'−')+Math.abs(x).toFixed(1)
function draw(n,imgs,j,part){
 const row=pages[n],ms=j*20
 box(0,0,W,H,bg)
 txt('QWEN4   /   LIBERO     ·     002',56,47,24,sea,700)
 txt('新指令　把黑碗放到桌上，抽屉保持打开',492,47,25,muted,600)
 txt('0'+(n+1)+'   /   03',1864,47,26,muted,700,'right')
 txt(row[0],56,111,43,ink,700)
 txt(['同一初始状态','1×　原速','0.2×　慢放','首拍结束','一秒末'][part],1864,111,32,part===3?rust:ink,700,'right')
 for(let side=0;side<2;side++){
   const [tag,title,col]=row[side+3], v=data[tag],x=56+side*920,w=888,z=v.bowl_z_mm,shift=z[j]-z[0]
   box(x,161,w,4,col)
   txt(title,x,201,30,col,700)
   const sign=v.grip_cmd[Math.max(0,Math.ceil(j/5)-1)]
   if(sign<=0) throw Error('expected close command')
   txt('夹爪命令  +'+sign.toFixed(2)+'  ·  夹紧',x+w,201,24,ink,600,'right')
   p.drawImage(imgs[side][j],16,192,608,374,x,236,w,546)
   box(x,727,w,55,'rgba(5,13,22,0.88)')
   txt('指间距  '+v.gap_mm[j].toFixed(1)+' mm',x+18,754,24,ink,600)
   txt('碗高度变化   '+signed(shift)+' mm',x+w-18,754,26,col,700,'right')
   const base=855,ww=w-10
   box(x+5,base,ww,1,'#536376')
   for(let t=0;t<=50;t+=5)box(x+5+ww*t/50,base-4,1,9,'#7a8a9f')
   p.beginPath()
   for(let k=0;k<=j;k++){
     const xx=x+5+k/50*ww,yy=base-(z[k]-z[0])*0.47
     if(k===0)p.moveTo(xx,yy);else p.lineTo(xx,yy)
   }
   p.strokeStyle=col;p.lineWidth=4;p.stroke()
   dot(x+5+ww*j/50,base-shift*0.47,7,col)
   txt('高度相对起点',x,811,20,muted)
   txt('0',x,916,19,muted)
   txt('1 s',x+w,916,20,muted,500,'right')
 }
 box(56,948,1808,1,'#2b4053')
 const cap=part===4?row[2]:part===3?(n===2?'第一拍两边都能夹住碗。观察后续的运动方向。':'刚过 100 ms，左边已经掉碗。右边仍然夹紧。'):row[1]
 txt(cap,56,991,31,part===4?sea:ink,650,'left',1580)
 txt(ms+' ms',1864,991,32,ink,700,'right')
 txt('每 20 ms 回放一次仿真状态　 /　曲线表示碗的竖直位移　 /　只展示改令后的一秒，未执行完整任务',56,1043,22,muted)
}
async function render(){
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pixel_format','rgba','-video_size',W+'x'+H,'-framerate','50','-i','pipe:0','-an','-c:v','libx264','-threads','6','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',process.argv[2]],{stdio:['pipe','inherit','inherit']})
 const done=once(ff,'close')
 for(let n=0;n<3;n++){
   const imgs=[[],[]]
   for(let b=0;b<2;b++)for(let j=0;j<=50;j++){
     const f=path.join('bowl_frames','002_'+pages[n][b+3][0]+'_1',String(j).padStart(3,'0')+'.jpg')
     imgs[b].push(await loadImage(f))
   }
   async function write(j,part,loops){
     draw(n,imgs,j,part)
     if(part===4||part===3) fs.writeFileSync('bowl-'+n+'-'+part+'.jpg',c.toBuffer('image/jpeg',94))
     const frame=Buffer.from(c.data())
     for(let k=0;k<loops;k++)if(!ff.stdin.write(frame))await once(ff.stdin,'drain')
   }
   await write(0,0,78)
   for(let j=0;j<50;j++)await write(j,1,1)
   await write(50,1,20)
   for(let j=0;j<50;j++){
     if(j===5)await write(5,3,68)
     await write(j,2,5)
   }
   await write(50,4,125)
   imgs.length=0
   if(global.gc)global.gc()
   console.log('rendered',n)
 }
 ff.stdin.end()
 if((await done)[0]!==0)throw Error('ffmpeg error')
}
render().catch(e=>{console.error(e.message);process.exit(1)})
