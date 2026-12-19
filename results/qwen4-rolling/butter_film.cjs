// node butter_film.cjs DIR EVENTS.json MOVIE.mp4 POSTER.jpg
// Static captions are valid only for the published draw 0.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const {spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
const [,,folder,events,movie,poster]=process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const W=1740,H=1050,canvas=createCanvas(W,H),p=canvas.getContext('2d')
const ink='#f3f9fc', dim='#bbcedf', bg='#101d2c', amber='#ffcb84', blue='#95d1ff', mint='#78e5be'
const data=JSON.parse(fs.readFileSync(events))
const list=[
  ['fixed','change','数据中的改令','改放在地板的空处',blue,2],
  ['first','change','同一句改令','改放在地板的空处',mint,1],
  ['first','floor','换一种说法','把黄油放在地板上',amber,1],
].map(([schedule,prompt,label,words,color,slot],i)=>{
  const row=data.find(x=>x.draw===0&&x.schedule===schedule&&x.prompt===prompt)
  const base=path.join(folder,schedule+'_'+prompt)
  const log=JSON.parse(fs.readFileSync(path.join(base,'info.json')))
  assert.equal(log.frames.length,151)
  assert.equal(row.first_frame_slot,slot)
  assert.equal(row.basket,i!==1)
  assert.equal(row.floor,i===1)
  assert.equal(row.missed,0)
  assert.deepEqual(row.off_target_slots,[])
  assert.equal(log.first_support_ms,row.first_floor_ms)
  assert.equal(log.last_hand_ms,row.last_hand_ms)
  assert.equal(row.first_open_slot,i===1?36:10)
  return {base,row,log,label,words,color,slot}
})
assert.deepEqual(list[0].row.versions.slice(2),list[1].row.versions.slice(2))
assert.deepEqual(list[1].row.versions,list[2].row.versions)
function rect(x,y,w,h,c){p.fillStyle=c;p.fillRect(x,y,w,h)}
function txt(s,x,y,px,color=ink,weight=500,align='left',max=1644){
  const set=v=>p.font=weight+' '+v+'px "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"'
  set(px)
  const measured=p.measureText(s).width
  if(measured>max)set(Math.floor(px*max/measured))
  p.fillStyle=color;p.textAlign=align;p.textBaseline='middle';p.fillText(s,x,y)
}
function draw(images,j){
  const ms=j*40
  rect(0,0,W,H,bg)
  txt('QWEN4    /    LIBERO     ·     黄油   015     /     同一初态与动作噪声',48,39,22,dim,600)
  txt('改令前的目标　放进篮子',1692,39,23,dim,600,'right')
  txt('早一拍用上改令，黄油会去哪里？',48,99,42,ink,700)
  txt((j===150?'末帧停留':'1× 原速')+'      '+(ms/1000).toFixed(2)+'  /  6.00 s',1692,100,26,ink,550,'right')
  rect(48,144,W-96,4,'#395069');rect(48,144,(W-96)*j/150,4,mint)
  for(const [i,v] of list.entries()){
    const x=48+i*560, w=524, z=v.log.frames[j], r=v.row
    assert.equal(z.t,ms)
    txt(['A','B','C'][i]+'　'+v.label,x,186,28,v.color,650)
    txt('首次采用 '+Math.round(r.first_frame_applied_ms)+' ms',x+w,187,21,dim,500,'right')
    txt('“'+v.words+'”',x-5,233,29,ink,600)
    p.drawImage(images[i],x,269,w,w)
    rect(x,793,w,72,'#1c3044')
    const status=ms>=r.first_open_applied_ms?'已发张开命令':'尚未发张开命令'
    txt(status,x+16,829,21,dim)
    const state=ms>=5000?(r.floor?'停在地板上':'留在篮里'):z.support?'接触地板':z.grip?'接触手指':'已离手'
    txt(state,x+w-16,829,25,v.color,600,'right')
  }
  const note=ms<2000?'先看左、中两路。同一句改令，只有约 100 ms 那一步选用的帧号不同。':
    ms<4000?'左、右两路约 1 秒就开始松手。中路仍夹住黄油，直到约 3.6 秒才发出张开命令。':
    '再看中、右两路。用图帧号相同，换了说法，黄油就进了篮子。'
  txt(note,48,920,31,ms>=4000?mint:ink,600)
  txt('一次配对回放　 ·　 中文为指令意译　 ·　 10 Hz 实时控制　 ·　 25 fps 状态重绘　 ·　 侧面镜头只用于回放',48,991,23,dim)
}
async function render(){
  const ff=spawn('ffmpeg',['-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,'-framerate','25','-i','pipe:0','-an','-c:v','libx264','-threads','5','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',movie],{stdio:['pipe','inherit','inherit']})
  const done=once(ff,'close')
  try{
    for(let j=0;j<=150;j++){
      const images=await Promise.all(list.map(v=>loadImage(path.join(v.base,String(j).padStart(4,'0')+'.jpg'))))
      draw(images,j)
      if(j===140) fs.writeFileSync(poster,canvas.toBuffer('image/jpeg',94))
      const frame=Buffer.from(canvas.data())
      for(let i=0;i<(j===150?75:1);i++)if(!ff.stdin.write(frame))await once(ff.stdin,'drain')
    }
  }finally{ff.stdin.end()}
  if((await done)[0]!==0) throw Error('ffmpeg failed')
}
render().catch(e=>{console.error(e);process.exitCode=1})
