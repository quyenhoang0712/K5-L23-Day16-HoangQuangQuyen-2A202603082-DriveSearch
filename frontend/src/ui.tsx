import {useEffect, useId, useRef, useState, type ReactNode} from 'react'
import {ArrowUpRight, CarFront, ChevronDown, Database, ExternalLink, Focus, Layers3, Maximize2, ScanLine, X} from 'lucide-react'
import {type T,type ImageItem,type Info,type Detail,methods,useResource,url} from './data'

export function Select({title,value,onChange,options,icon}:{title:string;value:string;onChange:(s:string)=>void;options:[string,string][];icon?:ReactNode}) {
 return <label className="field"><span className="field-label">{title}</span><span className="select-wrap">{icon}<select aria-label={title} value={value} onChange={e=>onChange(e.target.value)}>{options.map(([v,l])=><option key={v} value={v}>{l}</option>)}</select><ChevronDown size={15}/></span></label>
}
export const sourceOptions=(info:Info,t:T):[string,string][]=>info.sources.map(s=>[s,s==='Combined'?t('All sources','Tất cả nguồn'):s])
export function Cutoff({info,k,onChange,t}:{info:Info;k:number;onChange:(n:number)=>void;t:T}){
 return <div className="field"><span className="field-label">{t('Result limit','Số kết quả')}</span><div className="seg" role="group" aria-label="Top K">{info.cutoffs.map(v=><button type="button" key={v} aria-pressed={v===k} onClick={()=>onChange(v)}>Top {v}</button>)}</div></div>
}
export function Notice({error,retry,t}:{error?:string;retry?:()=>void;t:T}) {
 return <div role={error?'alert':'status'} className="notice">{error?t('Could not load this view.','Không thể tải dữ liệu.'):t('Loading local data…','Đang tải dữ liệu cục bộ…')}{error&&retry&&<button type="button" onClick={retry}>{t('Retry','Thử lại')}</button>}</div>
}
export function Source({name}:{name:string}){return <span className={'source '+(name==='BDD100K'?'bdd':'wiki')}><i/>{name}</span>}
export function Card({item,onOpen,t}:{item:ImageItem;onOpen:(i:ImageItem)=>void;t:T}){
 const ranked=item.rank!==undefined
 return <button type="button" className="card" onClick={()=>onOpen(item)} aria-label={t('Inspect','Chi tiết')+' '+item.id}>
  <div className="card-image"><img src={'/api/media/'+item.id} loading="lazy" decoding="async" alt={t('Traffic scene','Ảnh giao thông')+' · '+item.id}/>
   {ranked?<span className="rank"><span>#</span>{String(item.rank).padStart(2,'0')}</span>:<span className="rank split">{item.split}</span>}<span className="expand"><Maximize2 size={13}/></span>
  </div>
  <div className="card-body"><div className="card-id">{item.id}<ArrowUpRight size={15}/></div><Source name={item.source}/>
  <div className="card-foot">{ranked?<><span><Layers3 size={12}/>{methods[item.method!]}</span><strong title={t('Retrieval score','Điểm truy hồi')}>{item.score!.toFixed(6)}</strong></>:<><span>{item.width} × {item.height}</span><span>{item.license}</span></>}</div></div>
 </button>
}
export function Dialog({title,onClose,children,wide=false,t}:{title:string;onClose:()=>void;children:ReactNode;wide?:boolean;t:T}){
 const ref=useRef<HTMLDialogElement>(null)
 const titleId=useId()
 useEffect(()=>{
  const el=ref.current!;el.showModal()
  if('closedBy' in HTMLDialogElement.prototype)return()=>el.close()
  let pressedOutside=false
  const outside=(e:PointerEvent)=>{const r=el.getBoundingClientRect();return e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom}
  const onDown=(e:PointerEvent)=>{pressedOutside=outside(e)}
  const onUp=(e:PointerEvent)=>{if(pressedOutside&&outside(e))onClose()}
  el.addEventListener('pointerdown',onDown);el.addEventListener('pointerup',onUp)
  return()=>{el.removeEventListener('pointerdown',onDown);el.removeEventListener('pointerup',onUp);el.close()}
 },[onClose])
 return <dialog {...({closedby:'any'} as Record<string,string>)} className={wide?'dialog wide':'dialog'} ref={ref} onCancel={e=>{e.preventDefault();onClose()}} aria-labelledby={titleId}><div className="dialog-inner"><header><h2 id={titleId}>{title}</h2><button type="button" className="icon-button" autoFocus onClick={onClose} aria-label={t('Close','Đóng')}><X size={20}/></button></header>{children}</div></dialog>
}
export function ImageDetail({item,onClose,t}:{item:ImageItem;onClose:()=>void;t:T}){
 const d=useResource<Detail>(url('images/'+item.id,item.method?{method:item.method}:{}))
 const [boxes,setBoxes]=useState(true)
 return <Dialog title={t('Frame inspector','Chi tiết khung hình')} onClose={onClose} wide t={t}>
 {d.value?<><div className="modal-id"><b>{item.id}</b><Source name={item.source}/></div>
 <div className="frame-stage"><div className="frame-photo" style={{aspectRatio:item.width+'/'+item.height,width:'min(100%, '+(61*item.width/item.height)+'vh)'}}><img src={'/api/media/'+item.id+'?size=detail'} alt={item.id}/>{boxes&&d.value.detections.map((box,i)=><div key={i} className={'bbox '+(box.name==='person'?'person':'')} style={{left:box.box[0]*100+'%',top:box.box[1]*100+'%',width:(box.box[2]-box.box[0])*100+'%',height:(box.box[3]-box.box[1])*100+'%'}}><span>{box.name} {box.confidence.toFixed(2)}</span></div>)}</div></div>
 <div className="box-toolbar"><span><ScanLine size={16}/>YOLO11n · {d.value.detections.length} {t('detections','phát hiện')}</span><label><input type="checkbox" checked={boxes} onChange={e=>setBoxes(e.target.checked)}/> {t('Bounding boxes','Khung nhận diện')}</label></div>
 <div className="detail-data"><div><h3><Database size={16}/>{t('Image metadata','Thông tin ảnh')}</h3><dl>
 <dt>{t('Dimensions','Kích thước')}</dt><dd>{item.width} × {item.height} px</dd><dt>{t('Split','Tập')}</dt><dd>{item.split}</dd>
 <dt>{t('Provenance','Nguồn gốc')}</dt><dd>{item.provenance}</dd>
 {item.method&&<><dt>{t('Method','Phương pháp')}</dt><dd>{methods[item.method]}</dd><dt>{t('Retrieval score','Điểm truy hồi')}</dt><dd>{item.score?.toFixed(6)}</dd><dt>{t('Rank / Combined rank','Hạng / Hạng Combined')}</dt><dd>{item.rank} / {item.combined_rank}</dd></>}
 {d.value.spatial!==null&&<><dt>{t('Spatial score','Điểm không gian')}</dt><dd>{d.value.spatial.toFixed(6)}</dd></>}
 <dt>{t('Author','Tác giả')}</dt><dd>{d.value.author}</dd><dt>{t('License','Giấy phép')}</dt><dd><a href={d.value.license_url} target="_blank" rel="noreferrer">{item.license} <ExternalLink size={12}/></a></dd></dl>
 <a href={d.value.source_url} target="_blank" rel="noreferrer">{t('Official source','Nguồn chính thức')} <ExternalLink size={13}/></a></div>
 <div><h3><Focus size={16}/>{t('Class confidence','Độ tin cậy theo lớp')}</h3><div className="detection-list">{d.value.detections.map((b,i)=><div key={i}><span>{b.name}</span><code>{b.confidence.toFixed(4)}</code></div>)}{!d.value.detections.length&&<small>{t('No cached detections','Không có phát hiện trong cache')}</small>}</div></div></div></>:<Notice {...d} t={t}/>}</Dialog>
}
export function Hero({info,t,onOpen}:{info:Info;t:T;onOpen:(i:ImageItem)=>void}){
 const p=useResource<Detail>('/api/images/'+info.preview)
 const boxes=p.value?.detections.filter(b=>b.name==='car').sort((a,b)=>b.confidence-a.confidence).slice(0,3)||[]
 return <section className="hero"><div className="hero-scene"><img src={'/api/media/'+info.preview+'?size=detail'} alt=""/>{boxes.map((b,i)=><div className="hero-box" key={i} style={{left:b.box[0]*100+'%',top:b.box[1]*100+'%',width:(b.box[2]-b.box[0])*100+'%',height:(b.box[3]-b.box[1])*100+'%'}}><span>car {b.confidence.toFixed(2)}</span></div>)}</div><div className="hero-shade"/>
 <div className="hero-content"><span className="hero-tag"><ScanLine size={14}/>{t('Retrieval workspace','Không gian truy hồi')}</span><h1>{t('Search Explorer','Khám phá tìm kiếm')}</h1><p>Natural Language Retrieval for Autonomous Driving.</p></div>
 <button type="button" className="frame-link" disabled={!p.value} onClick={()=>p.value&&onOpen(p.value)}><CarFront size={13}/> BDD100K <ArrowUpRight size={12}/></button></section>
}
