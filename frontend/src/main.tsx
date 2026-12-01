import {useEffect,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {BarChart3, ChevronRight, Columns2, Database, Globe2, LayoutDashboard, LockKeyhole, Menu, Moon, ScanLine, Search, Sun} from 'lucide-react'
import '@fontsource-variable/geist'
import './style.css'
import {type Info,type ImageItem,type Lang,type Page,type T,pages,pageName,useResource} from './data'
import {Notice,ImageDetail} from './ui'
import {Compare,Dataset,Explorer,Research} from './views'
const icons={search:Search,compare:Columns2,research:BarChart3,dataset:Database}
const getPage=():Page=>pages.find(p=>location.hash==='#'+p)||'search'
function App(){
 const info=useResource<Info>('/api/info'),[page,setPage]=useState<Page>(getPage),[menu,setMenu]=useState(false),[detail,setDetail]=useState<ImageItem|null>(null)
 const [lang,setLang]=useState<Lang>(()=>localStorage.getItem('drivesearch.lang')==='vi'?'vi':'en')
 const [theme,setTheme]=useState(()=>localStorage.getItem('drivesearch.theme')==='light'?'light':'dark')
 const t:T=(en,vi)=>lang==='vi'?vi:en
 useEffect(()=>{document.documentElement.dataset.theme=theme;document.querySelector('meta[name="color-scheme"]')?.setAttribute('content',theme);localStorage.setItem('drivesearch.theme',theme)},[theme])
 useEffect(()=>{document.documentElement.lang=lang;localStorage.setItem('drivesearch.lang',lang)},[lang])
 useEffect(()=>{const sync=(e:StorageEvent)=>{if(e.key==='drivesearch.theme'&&(e.newValue==='light'||e.newValue==='dark'))setTheme(e.newValue);if(e.key==='drivesearch.lang'&&(e.newValue==='en'||e.newValue==='vi'))setLang(e.newValue)};window.addEventListener('storage',sync);return()=>window.removeEventListener('storage',sync)},[])
 useEffect(()=>{const nav=()=>{setPage(getPage());setMenu(false);setDetail(null);window.scrollTo(0,0)};window.addEventListener('hashchange',nav);return()=>window.removeEventListener('hashchange',nav)},[])
 useEffect(()=>{if(!menu)return;const close=(e:KeyboardEvent)=>{if(e.key==='Escape')setMenu(false)};window.addEventListener('keydown',close);return()=>window.removeEventListener('keydown',close)},[menu])
 const nav=(p:Page)=>{setMenu(false);if(page===p)window.scrollTo(0,0);location.hash=p}
 const props=info.value?{info:info.value,t,open:setDetail}:null
 return <div className="shell">{menu&&<button type="button" className="backdrop" aria-label={t('Close menu','Đóng menu')} onClick={()=>setMenu(false)}/>}
 <aside className={menu?'side open':'side'}><a href="#search" className="brand" onClick={()=>setMenu(false)}><span className="brand-symbol"><ScanLine size={31} strokeWidth={1.8}/><i/></span>Drive<span>Search</span></a>
 <div className="side-inner"><div className="nav-label">{t('Workspace','Không gian làm việc')}</div><nav>{pages.map(p=>{const Icon=icons[p];return <button type="button" className={'nav-item '+(p===page?'active':'')} key={p} aria-current={p===page?'page':undefined} onClick={()=>nav(p)}><Icon size={18}/><span>{pageName(p,t)}</span>{p===page&&<i/>}</button>})}</nav>
 <div className="side-bottom">{info.value&&<div className="snapshot"><div><Database size={15}/><b>{t('Dataset snapshot','Bộ dữ liệu')}</b></div><strong>{info.value.stats.total} <small>{t('images','ảnh')}</small></strong><div className="split-bar"><i style={{width:100*info.value.stats.development/info.value.stats.total+'%'}}/></div><p><span>Development</span><b>{info.value.stats.development}</b></p><p><span>Candidate</span><b>{info.value.stats.candidate}</b></p></div>}<div className="side-status"><LockKeyhole size={14}/>{t('Read-only workspace','Không gian chỉ đọc')}</div></div></div></aside>
 <main><header className="topbar"><div className="crumb"><button type="button" className="mobile icon-button" onClick={()=>setMenu(!menu)} aria-label={t('Open navigation','Mở điều hướng')} aria-expanded={menu}><Menu size={20}/></button><LayoutDashboard size={15}/><span>{t('Workspace','Không gian làm việc')}</span><ChevronRight size={13}/><b>{pageName(page,t)}</b></div>
 <div className="top-actions">{info.value&&<span className="online"><i/>{t('Local engine','Máy cục bộ')}</span>}<button type="button" className="lang" onClick={()=>setLang(lang==='en'?'vi':'en')} aria-label={t('Switch to Vietnamese','Chuyển sang tiếng Anh')}><Globe2 size={15}/>{lang.toUpperCase()}</button><button type="button" className="icon-button" aria-label={theme==='dark'?t('Light mode','Chế độ sáng'):t('Dark mode','Chế độ tối')} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={17}/>:<Moon size={17}/>}</button></div></header>
 <div className="content">{props?(page==='search'?<Explorer {...props} lang={lang}/>:page==='compare'?<Compare {...props}/>:page==='research'?<Research {...props}/>:<Dataset {...props}/>):<Notice {...info} t={t}/>}</div></main>
 {detail&&<ImageDetail key={detail.id} item={detail} onClose={()=>setDetail(null)} t={t}/>}</div>
}
createRoot(document.getElementById('root')!).render(<App/>)
