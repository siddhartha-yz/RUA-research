// node plate_film.cjs DIR PLATE_CHECKS.json MOVIE.mp4 POSTER.jpg
// Three time-aligned views from plate_replay.py. The last three seconds examine the final image.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
const [,,folder,events,movie,poster]=process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const W=1740,H=1050,canvas=createCanvas(W,H),p=canvas.getContext('2d')
const ink='#f3f9fc',dim='#b4cbd5',bg='#0d2029',amber='#ffc58b',blue='#9ed4ff',mint='#79e5bd'
const data=JSON.parse(fs.readFileSync(events))
const runs=[
 ['replay','示范命令重放','改令后的示范动作',mint],
 ['now','立即收到改令','首条命令就能读到新指令',blue],
 ['two','晚两拍收到改令','前 200 ms 仍按原令执行',amber],
].map(([name,title,note,color],i)=>{
 const src=path.join(folder,name)
 const frames=JSON.parse(fs.readFileSync(path.join(src,'info.json')))
 const result=data[name]
 assert.equal(frames.length,251)
 assert.equal(result.final_table,i!==0)
 assert.equal(result.final_plate,i!==1)
 assert.equal(result.new,i!==1)
 assert.equal(result.end_gap_mm,frames.at(-1).gap_xy_mm)
 assert.equal(result.final_hand,false)
 if(i===2){assert.equal(result.max_lift_mm,2.31);assert.equal(result.end_gap_mm,110.74)}
 return {name,title,note,color,src,frames,result}
})
function rect(x,y,w,h,c){p.fillStyle=c;p.fillRect(x,y,w,h)}
function txt(s,x,y,px,color=ink,weight=500,align='left',limit=1644){
 const font=n=>p.font=weight+' '+n+'px "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"'
 font(px)
 const len=p.measureText(s).width
 if(len>limit)font(Math.floor(px*limit/len))
 p.textAlign=align;p.textBaseline='middle';p.fillStyle=color;p.fillText(s,x,y)
}
function draw(images,j,zoom){
 const t=j*40
 rect(0,0,W,H,bg)
 txt('QWEN4    /    LIBERO     ·     第 11 号     /     改令后的终态检查',48,40,22,dim,600)
 txt('原令　打开炉灶　　　改令　把黑碗放在盘子上',1692,40,23,dim,500,'right')
 txt(zoom?'看最后一帧，碗到底停在哪里？':'碰到了盘子，就算放在盘子上吗？',48,99,43,ink,700)
 txt(zoom?'末帧局部放大':'仿真时间      '+(t/1000).toFixed(2)+'  /  10.00 s',1692,100,26,ink,550,'right')
 rect(48,144,W-96,4,'#38545b');rect(48,144,(W-96)*j/250,4,mint)
 for(const [i,item] of runs.entries()){
  const x=48+i*560,w=524,z=item.frames[j]
  assert.equal(t,z.ms)
  txt(['A','B','C'][i]+'　'+item.title,x,185,30,item.color,650,'left',w)
  txt(zoom?'最高抬起 '+item.result.max_lift_mm.toFixed(2)+' mm':item.note,x,232,24,ink,500,'left',w)
  if(zoom)p.drawImage(images[i],155,247,284,284,x,269,w,w)
  else p.drawImage(images[i],x,269,w,w)
  rect(x,793,w,73,'#173440')
  const contact=z.plate&&z.table?'同时碰桌和盘':z.plate?'碰盘，未碰桌':z.table?'碰桌，未碰盘':'未碰桌或盘'
  txt(contact,x+16,829,23,z.plate&&z.table?amber:ink,550,'left',207)
  txt('水平间距 '+(z.gap_xy_mm/10).toFixed(1)+' cm',x+w-16,829,22,dim,500,'right',254)
 }
 const note=zoom?'右侧碗与盘的水平中心相距 11.07 厘米。旧规则判为通过，但碗仍停在桌面上。':
 t<2700?'三个分支从同一状态开始。中、右两路共用同一动作头、相同历史和同一组动作噪声。':
 t<5500?'水平间距是碗和盘中心的水平距离。直接看两者是否接触，无法分辨碗在盘内还是盘边。':
 '右侧在 5.46 秒第一次碰到盘子。留意接下来碗底是否离开桌面。'
 txt(note,48,920,30,zoom?amber:ink,600)
 txt('暂停仿真等待计算　 ·　 接触每 20 ms 复核　 ·　 画面每 40 ms 一帧　 ·　 左路为示范命令的物理重放　 ·　 同一初态的事后复查',48,994,22,dim)
}
async function render(){
 const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,'-framerate','25','-i','pipe:0','-an','-c:v','libx264','-threads','5','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',movie],{stdio:['pipe','inherit','inherit']})
 const done=once(ff,'close')
 try{
  for(let j=0;j<=250;j++){
   const images=await Promise.all(runs.map(v=>loadImage(path.join(v.src,String(j).padStart(4,'0')+'.jpg'))))
   draw(images,j,j===250)
   if(j===250)fs.writeFileSync(poster,canvas.toBuffer('image/jpeg',94))
   const frame=Buffer.from(canvas.data())
   for(let i=0;i<(j===250?75:1);i++)if(!ff.stdin.write(frame))await once(ff.stdin,'drain')
  }
 }finally{ff.stdin.end()}
 if((await done)[0]!==0)throw Error('ffmpeg failed')
}
render().catch(e=>{console.error(e);process.exitCode=1})
