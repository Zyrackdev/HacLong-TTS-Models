"""Prepare real Nano assets for private CI review; no publishing."""
import hashlib,json,pathlib,subprocess,sys,urllib.request
from huggingface_hub import HfApi,hf_hub_download
root=pathlib.Path('review');root.mkdir(exist_ok=True)
repo='pnnbao-ump/VieNeu-TTS-v3-Nano'; rev=HfApi().model_info(repo).sha
rows=[]
for name in ['config.json','constants.npz','duration_predictor.onnx','text_encoder.onnx','vector_estimator.onnx','codec_decoder.onnx']:
 p=pathlib.Path(hf_hub_download(repo,name,revision=rev)); target=root/name; target.write_bytes(p.read_bytes()); rows.append({'path':name,'bytes':p.stat().st_size,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'url':f'https://huggingface.co/{repo}/resolve/{rev}/{name}'})
# Resolve upstream GitHub commit, not mutable branch URL.
req=urllib.request.Request('https://api.github.com/repos/pnnbao-ump/VieNeu-TTS/commits/HEAD',headers={'User-Agent':'HacLong-model-review'})
with urllib.request.urlopen(req,timeout=60) as r: commit=json.load(r)['sha']
url=f'https://raw.githubusercontent.com/pnnbao-ump/VieNeu-TTS/{commit}/src/vieneu/assets/voices_v3_nano.json'
with urllib.request.urlopen(url,timeout=60) as r: (root/'voices.json').write_bytes(r.read())
subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name('pack_nano.py')),str(root),str(root/'voices.json'),str(root/'nano.pack')],check=True)
p=root/'nano.pack'; rows.append({'path':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(root/'evidence.json').write_text(json.dumps({'revision':rev,'voices_commit':commit,'voices_url':url,'license_reviewed':False,'files':rows},indent=2))
print((root/'evidence.json').read_text())
