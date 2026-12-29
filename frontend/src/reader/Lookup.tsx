import { useEffect, useRef, useState } from "react";
import { Card } from "../shell/pages.tsx";
import { EDITION, HADITH, readJson } from "./studyTools.ts";

type Hit={ref:string; text:string; url?:string; source:string; quran:boolean};
type Book={hadiths:{hadithnumber:number|string;text:string}[]};
type Chapter={id:number; verses:{id:number;translation:string}[]};
const editions={
  quran:"Quran · Arabic or reference",
  english:"Quran · English translation",
  nawawi:"Forty Hadith of an-Nawawi · English",
  bukhari:"Sahih al-Bukhari · English",
  muslim:"Sahih Muslim · English",
};
export function Lookup({open}:{open:(id:string)=>void}){
  const [edition,setEdition]=useState<keyof typeof editions>("quran");
  const [term,setTerm]=useState("");
  const [results,setResults]=useState<Hit[]>([]);
  const [page,setPage]=useState(0);
  const [loading,setLoading]=useState(false);
  const [status,setStatus]=useState("");
  const control=useRef<AbortController|null>(null);
  useEffect(()=>()=>control.current?.abort(),[]);
  function reset(){control.current?.abort();setStatus("");setLoading(false);setResults([]);setPage(0);}
  async function search(){
    reset();
    const q=term.trim().toLowerCase();
    if (!q)return;
    const ctrl=new AbortController(); control.current=ctrl;
    const signal=AbortSignal.any([ctrl.signal,AbortSignal.timeout(30000)]);
    setLoading(true);
    try{
      let hits:Hit[]=[];
      if(edition==="quran"){
        const path="/api/v1/search?q="+encodeURIComponent(q);
        const data=await readJson(path,signal);
        if(ctrl.signal.aborted)return;
        hits=data.results.map((h:{ayah:string;text:string})=>({ref:h.ayah,text:h.text,source:data.source,quran:true}));
        setStatus(data.count>25?"Showing the first 25 of "+data.count+" matches. Refine the words to narrow your search.":data.count+(data.count===1?" match":" matches"));
      }else if(edition==="english"){
        const books:Chapter[]=await readJson(EDITION+"/quran_en.json",signal);
        for(const c of books) for(const v of c.verses)if(v.translation && (v.translation.toLowerCase().includes(q) || q===c.id+":"+v.id)){
          hits.push({ref:c.id+":"+v.id,text:v.translation,source:"Quran JSON · English translation",quran:true,url:"https://github.com/risan/quran-json"});
        }
      }else{
        const path=HADITH+"/eng-"+edition;
        const number=/^[1-9][0-9]{0,4}$/.test(q);
        const url=path+(number?"/"+q:"")+".min.json";
        const book:Book=await readJson(url,signal);
        for(const h of book.hadiths){
          if(!h.text || !h.hadithnumber)continue;
          if(number?String(h.hadithnumber)===q:h.text.toLowerCase().includes(q))
            hits.push({ref:String(h.hadithnumber),text:h.text,source:editions[edition],url:path+"/"+h.hadithnumber+".json",quran:false});
        }
      }
      if(ctrl.signal.aborted)return;
      setResults(hits);
      if(edition!=="quran")setStatus(hits.length+(hits.length===1?" match":" matches"));
      if(!hits.length)setStatus("No matching reference found. Check the edition, spelling or number.");
    }catch{if(!ctrl.signal.aborted)setStatus("This source or reference is unavailable. Check your connection or try another search.");}
    finally{if(!ctrl.signal.aborted)setLoading(false);}
  }
  return <div className="lookup">
    <Card title="Find a reference" icon="search">
      <form className="study-row fields" onSubmit={e=>{e.preventDefault();void search();}}>
        <label>Collection<select value={edition} onChange={e=>{reset();setTerm("");setEdition(e.target.value as keyof typeof editions);}}>
          {Object.entries(editions).map(([key,label])=><option key={key} value={key}>{label}</option>)}
        </select></label>
        <label>Search<input required maxLength={120} value={term} dir="auto" placeholder={edition==="quran"?"بسم الله or 2:255":edition==="english"?"e.g. patience":"Keyword or Hadith number"} onChange={e=>{reset();setTerm(e.target.value);}}/></label>
        <button className="btn btn-primary" disabled={!term.trim()||loading}>{loading?"Searching…":"Search"}</button>
      </form>
      <p className="muted">{edition==="quran"?"Search the verified Arabic text offline. Diacritics are optional.":edition==="english"?"Search an English translation online. Open any result to read the original Arabic.":"Search the selected translation from Hadith API. Numbering follows the listed edition. Check the original source for context."}</p>
      <div role="status">{status}</div>
    </Card>
    {results.slice(page*8,(page+1)*8).map((h,i)=><article className="card result" key={h.ref+"-"+i}>
      <div className="eyebrow">{h.source} · {h.ref}</div>
      <p lang={edition==="quran"?"ar":"en"} dir="auto">{h.text}</p>
      <div className="study-row">
        {h.quran?<><button className="btn btn-ghost" onClick={()=>open(h.ref+"-"+h.ref)}>Open in reader</button><a className="btn btn-ghost" href={"#/memorize/"+h.ref}>Memorize</a></>:null}
        {h.url?<a href={h.url} target="_blank" rel="noreferrer">Source ↗</a>:null}
      </div>
    </article>)}
    {results.length>8?<div className="study-row"><button className="btn btn-ghost" disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
    <span>{page+1} / {Math.ceil(results.length/8)}</span><button className="btn btn-ghost" disabled={(page+1)*8>=results.length} onClick={()=>setPage(page+1)}>Next</button></div>:null}
  </div>;
}
