"""Start the learner app locally. Never starts a scripted recognizer."""
import os
import shutil
import threading
import time
import webbrowser
from urllib.request import urlopen
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
source = ROOT / "tanzil_uthmani_v1.1.txt.txt"
quran = ROOT / "data/raw/quran" / source.name
if not quran.exists() and source.exists():
    quran.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, quran)

os.environ["APP_ENV"] = "production"
os.environ["RECITATION_PROVIDER"] = "ctc-baseline"
os.environ.pop("TAJWEED_ASSESSMENT_APPROVAL", None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", str(min(4, os.cpu_count() or 1)))
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
db = ROOT / "data/local/noor.sqlite3"
db.parent.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///" + db.as_posix())

import uvicorn
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend.app.main import app

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/", StaticFiles(directory=ROOT/"frontend/dist", html=True), name="reader")

def open_when_ready(port: int) -> None:
    url = f"http://127.0.0.1:{port}/"
    for _ in range(90):
        try:
            with urlopen(url + "api/v1/surahs", timeout=2) as response:
                if b"surah_number" in response.read(2048):
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(1)


if __name__ == "__main__":
    port = int(os.getenv("NOOR_PORT", "5173"))
    if os.getenv("NOOR_OPEN_BROWSER") == "1":
        threading.Thread(target=open_when_ready, args=(port,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)

