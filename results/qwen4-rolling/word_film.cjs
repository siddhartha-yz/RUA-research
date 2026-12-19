// node word_film.cjs DIR EVENTS.json MOVIE.mp4 POSTER.jpg OBSERVER.json
// Static captions are valid only for the published draw 0.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const {spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas')
const [,,folder,events,movie,poster,observer]=process.argv
GlobalFonts.loadFontsFromDir(process.env.NOTODIR||'/usr/share/fonts/opentype/noto')
const W=1740,H=1050,canvas=createCanvas(W,H),p=canvas.getContext('2d')
const ink='#f3f9fc', dim='#bbcedf', bg='#101d2c', amber='#ffcb84', blue='#95d1ff', mint='#78e5be'
const data=JSON.parse(fs.readFileSync(events))
const readings=JSON.parse(fs.readFileSync(observer))
const list=[
 ['recorded','篮子 → 地面（原版）','改放到地板上的空处',mint],
 ['direct','篮子 → 地面（改写）','把黄油放在地板上',blue],
 ['alone_direct','只说地面（改写）','把黄油放在地板上',amber],
].map(([name,label,words,color],i)=>{
 const row=data.find(x=>x.name===name)
 const base=path.join(folder,name)
 const log=JSON.parse(fs.readFileSync(path.join(base,'info.json')))
 assert.equal(log.frames.length,151)
 assert.equal(row.native,i!==0)
 assert.equal(row.new,i===0)
 assert.equal(log.first_support_ms,row.contacts.first_support_ms)
 assert.equal(log.last_hand_ms,row.contacts.last_hand_ms)
 assert.equal(row.first_open,i===0?33:10)
 assert.equal(readings[name].free.mention,'floor')
 assert.equal(readings[name].free.eos,true)
 return {base,row,log,label,words,color}
})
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
  txt('接管前　黄油正移向篮子',1692,39,23,dim,600,'right')
  txt('语言回答都说放地面，手会怎么动？',48,99,42,ink,700)
  txt((j===150?'末帧停留':'仿真时间')+'      '+(ms/1000).toFixed(2)+'  /  6.00 s',1692,100,26,ink,550,'right')
  rect(48,144,W-96,4,'#395069');rect(48,144,(W-96)*j/150,4,mint)
  for(const [i,v] of list.entries()){
    const x=48+i*560, w=524, z=v.log.frames[j], r=v.row
    assert.equal(z.t,ms)
    txt(['A','B','C'][i]+'　'+v.label,x,186,26,v.color,650)
    txt('回答　地面',x+w,187,23,v.color,500,'right')
    txt('“'+v.words+'”',x-5,233,29,ink,600)
    p.drawImage(images[i],x,269,w,w)
    rect(x,793,w,72,'#1c3044')
    const status=ms>=r.first_open*100?'已发张开命令':'尚未发张开命令'
    txt(status,x+16,829,21,dim)
    const state=ms>=5000?(r.new?'停在地板上':'留在篮里'):z.support?'接触地板':z.grip?'接触手指':'已离手'
    txt(state,x+w-16,829,25,v.color,600,'right')
  }
  const note=ms<1800?'同一起点、同一组噪声。第 0 拍就用上新文字和当前画面，三路都保留此前的候选动作。':
    ms<3800?'中、右两路都在 1 秒时发出张开命令。右路接管后从未读到原令文字。':
    '只有左侧把黄油带到地板。中、右两路都把黄油留在篮子里。'
  txt(note,48,920,31,ms>=4000?mint:ink,600)
  txt('第 15 号　 ·　 暂停仿真等待计算　 ·　 语言回答仅取接管初帧，未参与控制　 ·　 文字为意译，侧面镜头只用于回放',48,991,23,dim)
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
