"""Optional loopback-only setup for the registered speech checkpoint.
Run with python -m scripts.model_setup. The browser streams the four official files.
No microphone, credentials, executable model code or public upload service.
"""
import hashlib
import json
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from ml.acoustic.model_loader import JONATASGROSMAN_XLSR53_AR_SAFETENSORS as source

root = Path(__file__).resolve().parents[1]
dest = root / "weights" / "jonatasgrosman-xlsr53-ar" / source.revision
dest.mkdir(parents=True, exist_ok=True)
files = {n: source.repository + "/resolve/" + source.revision + "/" + n
         for n in ("config.json", "preprocessor_config.json", "vocab.json", source.weight_file)}
files["001001.mp3"] = "https://everyayah.com/data/Alafasy_128kbps/001001.mp3"
files["tanzil-quran-data-1.0.js"] = "https://tanzil.net/res/text/metadata/quran-data.js"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
lock = Lock()

def target(name):
    if name not in files:
        raise HTTPException(404)
    if name.endswith(".js"):
        return root / "data/raw/quran" / name
    if name.endswith(".mp3"):
        return root / "data" / "raw" / name
    return dest / name

@app.get("/", response_class=HTMLResponse)
def index():
    pending = {n: u for n,u in files.items() if not target(n).exists()}
    return """<!doctype html><meta charset=utf-8><title>Noor • Local speech setup</title>
<style>body{max-width:740px;margin:12vh auto;font:18px/1.6 system-ui;color:#10483a}button{padding:12px 22px;background:#165442;color:white;border:none;border-radius:8px}pre{white-space:pre-wrap}</style>
<h1>Local Arabic recognition</h1><p>Install the registered Wav2Vec2 model from Hugging Face (1.26 GB), Tanzil metadata and an Alafasy sample from EveryAyah for checking speech recognition. The server checks the model digest before installing.</p>
<button onclick="install(this)">Install missing files</button><pre id="log"></pre>
<script>const files=""" + json.dumps(pending) + """;
async function install(btn){
 btn.disabled=true;
 for(const [name,url] of Object.entries(files)){
 const row=document.createElement("div");document.getElementById("log").append(row);
 try{
 row.innerText="Fetching "+name;
 const r=await fetch(url,{credentials:"omit",referrerPolicy:"no-referrer"});
 if(!r.ok)throw Error("Source "+r.status);
 const reader=r.body.getReader();let size=0;let parts=[],pending=0;
 while(true){
 const {value,done}=await reader.read();
 if(value){parts.push(value);pending+=value.byteLength}
 if(done||pending>=4194304){
 const resp=await fetch('/file/'+name+'?offset='+size+'&final='+done,{method:'POST',headers:{'X-Noor-Setup':'1'},body:new Blob(parts)});
 if(!resp.ok)throw Error(await resp.text());
 size+=pending;pending=0;parts=[];
 row.innerText=name+" • "+(size/1048576).toFixed(2)+" MB";
 }
 if(done)break;
 }
 row.innerText+=" • complete";
 }catch(e){row.innerText=name+" • "+e.message}
 }
 btn.innerText="Finished";
}</script>"""

@app.post("/file/{name}")
async def receive(name:str,offset:int,final:bool,request:Request):
    if request.headers.get('x-noor-setup')!='1' or request.headers.get('origin')!='http://127.0.0.1:5188':
        raise HTTPException(403)
    path=target(name)
    if not 0 <= int(request.headers.get('content-length','-1')) <= 10_000_000:
        raise HTTPException(413)
    body=await request.body()
    tmp=path.with_suffix(path.suffix+'.partial')
    with lock:
        if path.exists() or (offset and (not tmp.exists() or offset!=tmp.stat().st_size)):
            raise HTTPException(409)
        if offset+len(body)>(1_300_000_000 if name==source.weight_file else 2_000_000):
            raise HTTPException(413)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open('ab' if offset else 'wb') as f:
            f.write(body)
        if final:
            if name==source.weight_file:
                with tmp.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=source.weight_sha256:
                        raise HTTPException(422,"Unexpected model checksum")
            elif name.endswith(".js"):
                from backend.app.services.surah_metadata import EXPECTED_SHA256
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != EXPECTED_SHA256:
                    raise HTTPException(422, "Unexpected metadata checksum")
            elif name.endswith('.json'):
                doc=json.loads(tmp.read_bytes())
                if not isinstance(doc,dict) or "auto_map" in doc:
                    raise HTTPException(422)
            else:
                with tmp.open('rb') as f:
                    if f.read(3)[:2] not in (b'ID',b'\xff\xfb',b'\xff\xf3'):
                        raise HTTPException(422)
            os.replace(tmp,path)
    return {"saved":final}

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=5188,access_log=False)
