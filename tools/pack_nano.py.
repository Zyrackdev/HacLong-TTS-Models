"""Host-only conversion of upstream Nano preset assets; no Python on Android."""
import argparse,json,struct,pathlib,numpy as np
p=argparse.ArgumentParser();p.add_argument('model',type=pathlib.Path);p.add_argument('voices',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args()
c=json.loads((a.model/'config.json').read_text());v=json.loads(a.voices.read_text());n=np.load(a.model/'constants.npz',allow_pickle=False)
with a.output.open('wb') as f:
 def i(x): f.write(struct.pack('>i',x))
 def s(x): b=x.encode();i(len(b));f.write(b)
 def tensor(x,shape):
  x=np.asarray(x,dtype=np.float32);assert x.shape==shape and np.isfinite(x).all();f.write(x.astype('>f4').tobytes())
 f.write(b'NANO1');i(c['bos_id']);i(c['eos_id']);i(c['pad_id']);f.write(struct.pack('>d',c.get('flow_fps',24000/256/6)))
 for m in (c['vocab'],c.get('emotion_tags',{})):
  i(len(m))
  for k,val in m.items():
   s(k);i(val) if m is c['vocab'] else s(val)
 tensor(n['null_spk'],(192,));tensor(n['null_style'],(50,256));s(v.get('default_voice') or next(iter(v['presets'])));i(len(v['presets']))
 for name,voice in v['presets'].items():
  s(name);tensor(voice['speaker_emb'],(192,));tensor(voice['style'],(50,256))
