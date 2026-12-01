import {useEffect, useId, useRef, useState} from 'react'
import {ArrowUpRight, Boxes, CheckCheck, ChevronLeft, ChevronRight, Database, Fingerprint, Grid2X2, Images, Layers3, List, LockKeyhole, Scan, Search, SlidersHorizontal, Target} from 'lucide-react'
import {Card, Cutoff, Dialog, Hero, Notice, Select, sourceOptions} from './ui'
import {chartName, fmtMetric, methods, useResource, url, type Info, type ImageItem, type Lang, type T, type Comparison, type Metric} from './data'

type Props={info:Info;t:T;open:(i:ImageItem)=>void}
const methodChoices=(info:Info):[string,string][]=>info.methods.map(m=>[m,methods[m]])
function Heading({title,desc}:{title:string;desc:string}){return <div className="heading"><h1>{title}</h1><p>{desc}</p></div>}
export function Explorer({info,t,open,lang}:{lang:Lang}&Props){
 const [method,setMethod]=useState(info.primary),[source,setSource]=useState('Combined'),[k,setK]=useState(10)
 const [query,setQuery]=useState(info.queries[lang]),[submitted,setSubmitted]=useState(info.queries[lang])
 const [layout,setLayout]=useState('grid')
 const input=useRef<HTMLInputElement>(null)
 useEffect(()=>{const key=(e:KeyboardEvent)=>{if(e.key==='/'&&!document.querySelector('dialog[open]')&&!['INPUT','SELECT','TEXTAREA'].includes((e.target as Element).tagName)){e.preventDefault();input.current?.focus()}};window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)},[])
 useEffect(()=>{setQuery(q=>Object.values(info.queries).includes(q)?info.queries[lang]:q);setSubmitted(q=>Object.values(info.queries).includes(q)?info.queries[lang]:q)},[info,lang])
 const result=useResource<{items:ImageItem[]}>(url('search',{q:submitted,method,source,k}))
 return <><Hero info={info} t={t} onOpen={open}/>
 <form className="controls search-controls" onSubmit={e=>{e.preventDefault();if(query===submitted)result.retry();else setSubmitted(query)}}>
 <div className="control-title"><div><SlidersHorizontal size={17}/><h2>{t('Search configuration','Cấu hình tìm kiếm')}</h2></div><span className="locked"><LockKeyhole size={12}/>{t('Locked protocol','Giao thức đã khóa')}</span></div>
 <label className="field-label" htmlFor="query">{t('Natural language query','Truy vấn ngôn ngữ tự nhiên')}</label>
 <div className="query-row"><div className="query"><Search size={19}/><input ref={input} id="query" maxLength={200} value={query} onChange={e=>setQuery(e.target.value)} autoComplete="off" spellCheck={false}/><kbd>/</kbd></div><button className="primary" type="submit"><Search size={16}/>{t('Search','Tìm kiếm')}</button></div>
 {result.error==='unsupported_query'&&<div role="alert" className="query-error">{t('This study evaluates only the following query','Nghiên cứu chỉ đánh giá truy vấn sau')} <button type="button" onClick={()=>{setQuery(info.queries[lang]);setSubmitted(info.queries[lang])}}>{info.queries[lang]}</button></div>}
 <div className="filter-row"><Select title={t('Retrieval method','Phương pháp truy hồi')} value={method} onChange={setMethod} options={methodChoices(info)} icon={<Layers3 size={15}/>}/>
 <Select title={t('Dataset source','Nguồn dữ liệu')} value={source} onChange={setSource} options={sourceOptions(info,t)} icon={<Database size={15}/>}/><Cutoff info={info} k={k} onChange={setK} t={t}/></div></form>
 <div className="result-heading"><div><h2>{t('Ranked results','Kết quả xếp hạng')}</h2>{result.value&&<span className="count">{result.value.items.length}</span>}</div><div className="result-tools"><span className="result-method"><i/>{methods[method]}</span><div className="view-switch">{[['grid',Grid2X2],['list',List]].map(([v,I])=>{const Icon=I as typeof List;return <button type="button" key={String(v)} title={v==='grid'?t('Grid view','Dạng lưới'):t('List view','Danh sách')} aria-label={v==='grid'?t('Grid view','Dạng lưới'):t('List view','Danh sách')} aria-pressed={v===layout} onClick={()=>setLayout(String(v))}><Icon size={15}/></button>})}</div></div></div>
 {result.value?<div className={'cards '+(layout==='list'?'as-list':'')}>{result.value.items.map(i=><Card key={i.id} item={i} onOpen={open} t={t}/>)}</div>:result.error!=='unsupported_query'?<Notice {...result} t={t}/>:null}</>
}
function delta(lo:number|null,hi:number|null,unit:string,t:T){
 if(lo===null||hi===null)return t('Undefined (zero baseline)','Không xác định (mốc bằng 0)')
 const f=(x:number)=>(x>0?'+':'')+Number(x.toFixed(2))
 return (lo===hi?f(lo):'['+f(lo)+', '+f(hi)+']')+' '+unit
}
export function Compare({info,t,open}:Props){
 const [left,setLeft]=useState(info.primary),[right,setRight]=useState('hybrid_1'),[source,setSource]=useState('Combined'),[k,setK]=useState(10)
 const data=useResource<Comparison>(url('compare',{left,right,source,k}))
 return <><Heading title={t('Algorithm Comparison','So sánh thuật toán')} desc={t('Compare two locked rankings on the same candidate pool.','Đối chiếu hai bảng xếp hạng đã khóa trên cùng tập candidate.')}/>
 <div className="controls filter-row"><Select title={t('Dataset source','Nguồn dữ liệu')} value={source} onChange={setSource} options={sourceOptions(info,t)}/><Cutoff info={info} k={k} onChange={setK} t={t}/></div>
 {data.value&&<div className="delta-panel"><div><div className="field-label">{t('Precision change · right minus left','Chênh lệch precision · phải trừ trái')}</div><b>P@{k}</b></div><div><small>{t('Absolute change','Thay đổi tuyệt đối')}</small><strong>{delta(data.value.change.delta_pp_min,data.value.change.delta_pp_max,t('pp','điểm %'),t)}</strong></div><div><small>{t('Relative change','Thay đổi tương đối')}</small><strong>{delta(data.value.change.relative_pct_min,data.value.change.relative_pct_max,'%',t)}</strong></div></div>}
 <div className="comparison">{(['left','right'] as const).map(side=>{const val=side==='left'?left:right,m=data.value?.[side];return <section key={side} className="compare-column"><Select title={side==='left'?t('Left method · baseline','Bên trái · mốc so sánh'):t('Right method','Phương pháp bên phải')} options={methodChoices(info)} onChange={side==='left'?setLeft:setRight} value={val}/>{m&&<div className="metric-strip"><div><small>Precision@{k}</small><b>{fmtMetric(m)}</b></div><div><small>Positive</small><b>{m.positives}</b></div><div><small>Uncertain</small><b>{m.uncertain}</b></div></div>}
 {data.value?<div className="compare-cards">{data.value[side==='left'?'left_items':'right_items'].map(i=><Card key={i.id} item={i} onOpen={open} t={t}/>)}</div>:<Notice {...data} t={t}/>}</section>})}</div><p className="note">{t('Brackets show precision bounds permitted by Uncertain labels. Shared uncertain images count consistently in both rankings.','Khoảng trong ngoặc là cận precision do nhãn Uncertain. Ảnh Uncertain chung được xử lý nhất quán ở hai bên.')}</p></>
}
export function Research({info,t}:Props){
 const [source,setSource]=useState('Combined'),[chart,setChart]=useState('')
 const tableTitleId=useId()
 const data=useResource<{observed:string;table:Record<string,Record<number,Metric>>}>(url('research',{source}))
 const s=info.stats
 const stats=[[t('Total images','Tổng số ảnh'),s.total,Images],['Development',s.development,Layers3],['Candidate',s.candidate,Database],[t('Reviewed pool','Ảnh đã đánh giá'),s.reviewed,CheckCheck],[t('Candidate pending','Candidate chờ duyệt'),s.pending,Scan],[t('Provenance verified','Xác minh nguồn gốc'),s.verified+'/'+s.total,Fingerprint],[t('YOLO detections','Phát hiện YOLO'),s.detections,Boxes],[t('Retrieval methods','Phương pháp truy hồi'),s.methods,Target]] as const
 return <><Heading title={t('Research Dashboard','Bảng nghiên cứu')} desc={t('Dataset coverage and observed precision under the locked evaluation protocol.','Phạm vi dữ liệu và precision quan sát được theo giao thức đã khóa.')}/>
 <div className="stat-grid">{stats.map(([name,value,Icon])=><div key={name} className="stat"><Icon size={18}/><span>{name}</span><b>{value.toLocaleString()}</b></div>)}</div>
 <div className="controls"><div className="table-head"><h2 id={tableTitleId}>{t('Candidate precision','Precision trên candidate')}</h2><Select title={t('Dataset source','Nguồn dữ liệu')} value={source} onChange={setSource} options={sourceOptions(info,t)}/></div>
 {data.value?<div tabIndex={0} role="region" aria-labelledby={tableTitleId} className="table-wrap"><table><thead><tr><th>{t('Method','Phương pháp')}</th>{info.cutoffs.map(k=><th key={k}>P@{k}</th>)}</tr></thead><tbody>{info.methods.map(m=><tr key={m}><th>{methods[m]}{m===info.primary&&<small className="designation">{t('Locked Primary Method','Locked Primary Method')}</small>}{m===data.value!.observed&&<small className="designation green">{t('Best Observed Candidate Performance · Combined','Best Observed Candidate Performance · Combined')}</small>}</th>{info.cutoffs.map(k=><td key={k}>{fmtMetric(data.value!.table[m][k])}</td>)}</tr>)}</tbody></table></div>:<Notice {...data} t={t}/>}
 <p className="note">{t('Brackets give lower and upper precision bounds for Uncertain judgments. Coverage is limited to pooled Top-20 results.','Dấu ngoặc biểu thị cận dưới và cận trên do nhãn Uncertain. Phạm vi đánh giá là hợp các Top-20.')}</p></div>
 <div className="result-heading"><div><h2>{t('Ablation figures','Biểu đồ ablation')}</h2><span className="count">{info.charts.length}</span></div></div><div className="chart-grid">{info.charts.map(c=><button type="button" className="chart-card" key={c} onClick={()=>setChart(c)}><img loading="lazy" src={'/api/charts/'+c} alt={chartName(c,t)}/><span>{chartName(c,t)} <ArrowUpRight size={16}/></span></button>)}</div>
 {chart&&<Dialog title={chartName(chart,t)} onClose={()=>setChart('')} wide t={t}><img className="chart-full" src={'/api/charts/'+chart} alt={chartName(chart,t)}/></Dialog>}</>
}
export function Dataset({info,t,open}:Props){
 const [source,setSource]=useState('Combined'),[split,setSplit]=useState('all'),[page,setPage]=useState(1)
 const data=useResource<{items:ImageItem[];pages:number;total:number}>(url('dataset',{source,split,page}))
 return <><Heading title={t('Dataset Explorer','Khám phá dữ liệu')} desc={t('Inspect individual frames from BDD100K Images 10K and Wikimedia Commons.','Xem từng khung hình từ BDD100K Images 10K và Wikimedia Commons.')}/>
 <div className="controls filter-row"><Select title={t('Dataset source','Nguồn dữ liệu')} value={source} onChange={v=>{setSource(v);setPage(1)}} options={sourceOptions(info,t)}/><Select title={t('Dataset split','Tập dữ liệu')} value={split} onChange={v=>{setSplit(v);setPage(1)}} options={[['all',t('All splits','Tất cả tập')],['development','Development'],['candidate','Candidate']]}/></div>
 {data.value?<><div className="result-heading"><div><h2>{t('Dataset frames','Khung hình dữ liệu')}</h2><span className="count">{data.value.total}</span></div><div className="pager"><button type="button" aria-label={t('Previous page','Trang trước')} disabled={page===1} onClick={()=>setPage(page-1)}><ChevronLeft size={16}/></button>{page} / {data.value.pages}<button type="button" aria-label={t('Next page','Trang sau')} disabled={page===data.value.pages} onClick={()=>setPage(page+1)}><ChevronRight size={16}/></button></div></div>
 <div className="cards">{data.value.items.map(i=><Card key={i.id} item={i} onOpen={open} t={t}/>)}</div></>:<Notice {...data} t={t}/>}</>
}
