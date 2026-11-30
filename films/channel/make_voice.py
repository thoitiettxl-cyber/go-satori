"""Generate the channel film's Vietnamese narration with the local VieNeu-TTS SDK.
Run from the VieNeu-TTS repo or any env with `vieneu` installed:
  uv run python /home/ubuntu/repos/go-satori/films/channel/make_voice.py
Writes per-shot clips and a continuous 48 kHz mono voice track to go-satori/out/channel_voice/."""
import json, os, subprocess, time
import numpy as np, soundfile as sf
from vieneu import Vieneu

GO='/home/ubuntu/repos/go-satori'
OUT=os.path.join(GO,'out','channel_voice')
os.makedirs(OUT,exist_ok=True)
script=json.load(open(os.path.join(GO,'films','channel','narration.json'),encoding='utf8'))
print('loading VieNeu')
tts=Vieneu()
sr=tts.sample_rate
shot_secs=20.0
voice=np.zeros(int(len(script)*shot_secs*sr),np.float32)
report=[]
for i, sid in enumerate(script, 1):
    txt=script[sid]; dst=os.path.join(OUT,sid+'.wav')
    t=time.time(); audio=tts.infer(txt,voice='Hải Đăng').astype(np.float32)
    raw_secs=len(audio)/sr
    # keep every chapter inside its 20-second window; tempo-map only rare overruns
    if raw_secs>18.7:
        tmp=os.path.join(OUT,sid+'_raw.wav'); sf.write(tmp,audio,sr)
        fac=min(1.35,raw_secs/18.3)
        subprocess.run(['ffmpeg','-y','-v','error','-i',tmp,'-af',f'atempo={fac:.4f}',dst],check=True)
        audio,rsr=sf.read(dst,dtype='float32'); assert rsr==sr
    else:
        sf.write(dst,audio,sr)
    secs=len(audio)/sr
    at=int(((i-1)*shot_secs+.75)*sr)
    end=min(len(voice),at+len(audio))
    voice[at:end]+=audio[:end-at]
    report.append(dict(shot=sid,seconds=round(secs,2),raw=round(raw_secs,2),gen=round(time.time()-t,2),words=len(txt.split())))
    print(sid,report[-1],flush=True)
sf.write(os.path.join(OUT,'voice_track.wav'),voice,sr)
json.dump(report,open(os.path.join(OUT,'report.json'),'w'),ensure_ascii=False,indent=1)
print('voice_track',len(voice)/sr,'seconds',sr,'Hz',os.path.join(OUT,'voice_track.wav'))
