"""Measure an actual recitation from an existing local file at real-time pace.
Requires av and httpx. A timing diagnostic, not a held-out accuracy study.
"""
import argparse
import time
from pathlib import Path

import av
import httpx
import numpy as np


def pcm(path):
    with av.open(str(path)) as src:
        convert = av.AudioResampler(format="s16", layout="mono", rate=16000)
        blocks = []
        for frame in src.decode(audio=0):
            blocks.extend(out.to_ndarray().ravel() for out in convert.resample(frame))
        blocks.extend(out.to_ndarray().ravel() for out in convert.resample(None))
    return np.concatenate(blocks)


def measure(path, url, passage, paced=True, repeat=1):
    audio = pcm(path)
    print("Duration", len(audio)/16000, "s")
    timings = []
    first = []
    api = "/api/v1/recitation/sessions"
    with httpx.Client(base_url=url, trust_env=False, timeout=30) as client:
        for run in range(repeat):
            session = client.post(api, json={"passage_id": passage}).raise_for_status().json()
            assert session["provider"]["provider_id"] == "ctc-baseline"
            endpoint = api + "/" + session["session_id"]
            start = time.perf_counter()
            heard = False
            try:
                for seq, i in enumerate(range(0, len(audio), 8000)):
                    data = audio[i:i+8000]
                    if len(data) < 8000:
                        data = np.pad(data, (0,8000-len(data)))
                    headers = {"Content-Type":"audio/L16;rate=16000;channels=1",
                               "X-Sequence-Number":str(seq), "X-Stream-Start-Ms":str(seq*500),
                               "X-Capture-Start-Ts":str((start+seq*0.5)*1000)}
                    due = start + (seq + 1)*0.5
                    if paced:
                        time.sleep(max(0, due-time.perf_counter()))
                    sent = time.perf_counter()
                    reply = client.post(endpoint+"/audio", headers=headers,
                                        content=data.astype(">i2").tobytes()).raise_for_status().json()
                    arrived = time.perf_counter()
                    timings.append(arrived - (due if paced else sent))
                    if (reply.get("interim_text") or reply["heard_letters"]) and not heard:
                        first.append(round(arrived-start,3))
                        heard = True
                    print(run, seq, round(arrived-start,3), reply["status"],reply["last_valid_word_id"],
                          reply.get("interim_text") if run == 0 else "", round(timings[-1],3))
            finally:
                final = client.post(endpoint+"/end").raise_for_status().json()
                print("Last confirmed at stop", final["last_valid_word_id"])
    print("First letters (s)", first, "n",len(timings), "p95 chunk response (s)", round(float(np.percentile(timings,95)),3))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--path",type=Path,default=Path("data/raw/001001.mp3"))
    parser.add_argument("--url",default="http://127.0.0.1:5173")
    parser.add_argument("--passage",default="1:1-1:7")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--repeat",type=int,default=1)
    args=parser.parse_args()
    measure(args.path,args.url,args.passage,not args.fast,args.repeat)

