import {useEffect, useState} from 'react'

export type Lang = 'en'|'vi'
export type T = (en:string, vi:string)=>string
export type Page = 'search'|'compare'|'research'|'dataset'
export type ImageItem = {id:string; source:string; split:string; license:string; provenance:string; width:number; height:number; rank?:number; combined_rank?:number; score?:number; method?:string}
export type Detail = ImageItem & {author:string;source_url:string;license_url:string;size_bytes:number;spatial:number|null;detections:{name:string;confidence:number;box:number[]}[]}
export type Stats = {total:number;development:number;candidate:number;reviewed:number;pending:number;verified:number;detections:number;methods:number}
export type Info = {methods:string[];sources:string[];cutoffs:number[];primary:string;queries:Record<Lang,string>;stats:Stats;preview:string;seed:number;charts:string[]}
export type Metric = {precision:number|null;lower_bound:number;upper_bound:number;positives:number;uncertain:number}
export type Change = {delta_pp_min:number;delta_pp_max:number;relative_pct_min:number|null;relative_pct_max:number|null}
export type Comparison = {left:Metric;right:Metric;change:Change;left_items:ImageItem[];right_items:ImageItem[]}
export const methods:Record<string,string> = {v1:'V1 Class Search',v2:'V2 CLIP Original',v3:'V3 Spatial Search',v4:'V4 Original Hybrid',prompt_4:'Prompt 4',hybrid_1:'Hybrid 1 Class + Spatial'}
export const pages:Page[] = ['search','compare','research','dataset']
export const pageName = (p:Page,t:T)=>({search:t('Search Explorer','Khám phá tìm kiếm'),compare:t('Algorithm Comparison','So sánh thuật toán'),research:t('Research Dashboard','Bảng nghiên cứu'),dataset:t('Dataset Explorer','Khám phá dữ liệu')}[p])
export const chartName=(id:string,t:T)=>({
 '01_candidate_precision':t('Precision across methods','Precision theo phương pháp'),
 '02_class_and_spatial':t('Class vs. Class + Spatial','Class và Class + Spatial'),
 '03_cross_domain':t('Cross-domain comparison','So sánh theo nguồn'),
 '04_development_candidate':t('Development vs. candidate','Development và candidate'),
 '05_prompt_engineering':t('Prompt engineering','Ảnh hưởng của prompt'),
 '06_activation':t('GELU vs. QuickGELU','GELU và QuickGELU'),
 '07_negative_composition':t('Negative result composition','Phân bố kết quả Negative')
}[id] || id)
export const fmtMetric=(m:Metric)=>m.precision===null?'['+m.lower_bound.toFixed(2)+', '+m.upper_bound.toFixed(2)+']':m.precision.toFixed(2)
export const url=(route:string,params:Record<string,string|number>)=>'/api/'+route+'?'+new URLSearchParams(Object.entries(params).map(([k,v])=>[k,String(v)]))
export function useResource<TData>(address:string) {
 const [attempt,setAttempt]=useState(0)
 const [state,setState]=useState<{address:string;value?:TData;error?:string}>({address:''})
 useEffect(()=>{
   const controller=new AbortController()
   setState({address})
   fetch(address,{signal:controller.signal}).then(async res=>{
     if(!res.ok){const body=await res.json().catch(()=>({}));throw new Error(typeof body.detail==='string'?body.detail:'request_failed')}
     return res.json()
   }).then(value=>{if(!controller.signal.aborted)setState({address,value})})
    .catch(error=>{if(!controller.signal.aborted)setState({address,error:error.message})})
   return ()=>controller.abort()
 },[address,attempt])
 return {...(state.address===address?state:{}),retry:()=>setAttempt(n=>n+1)}
}
