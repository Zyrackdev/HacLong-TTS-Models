"""Prepare real Nano assets for CI review; no publishing."""

import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

root = pathlib.Path("review")
root.mkdir(exist_ok=True)

repo = "pnnbao-ump/VieNeu-TTS-v3-Nano"
rev = HfApi().model_info(repo).sha

print("Nano model revision:", rev, flush=True)

rows = []

for name in [
    "config.json",
    "constants.npz",
    "duration_predictor.onnx",
    "text_encoder.onnx",
    "vector_estimator.onnx",
    "codec_decoder.onnx",
]:
    print("Downloading:", name, flush=True)

    p = pathlib.Path(
        hf_hub_download(repo, name, revision=rev)
    )

    target = root / name
    target.write_bytes(p.read_bytes())

    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()

    rows.append({
        "path": name,
        "bytes": p.stat().st_size,
        "sha256": sha,
        "url": f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
    })

    print("Verified:", name, flush=True)

# Resolve upstream commit without GitHub REST API.

commit = subprocess.check_output(
    [
        "git",
        "ls-remote",
        "https://github.com/pnnbao-ump/VieNeu-TTS.git",
        "HEAD",
    ],
    text=True,
    timeout=60,
).split()[0]

if len(commit) != 40 or any(
    c not in "0123456789abcdef" for c in commit
):
    raise ValueError("Invalid upstream commit")

print("Upstream voices commit:", commit, flush=True)

url = (
    "https://raw.githubusercontent.com/"
    f"pnnbao-ump/VieNeu-TTS/{commit}/"
    "src/vieneu/assets/voices_v3_nano.json"
)

print("Downloading Nano voices:", url, flush=True)

with urllib.request.urlopen(url, timeout=60) as r:
    (root / "voices.json").write_bytes(r.read())

print("Building nano.pack", flush=True)

subprocess.run(
    [
        sys.executable,
        str(
            pathlib.Path(__file__).with_name(
                "pack_nano.py"
            )
        ),
        str(root),
        str(root / "voices.json"),
        str(root / "nano.pack"),
    ],
    check=True,
)

p = root / "nano.pack"

rows.append({
    "path": p.name,
    "bytes": p.stat().st_size,
    "sha256": hashlib.sha256(
        p.read_bytes()
    ).hexdigest(),
})

evidence = {
    "revision": rev,
    "voices_commit": commit,
    "voices_url": url,
    "license_reviewed": False,
    "files": rows,
}

(root / "evidence.json").write_text(
    json.dumps(evidence, indent=2)
)

print((root / "evidence.json").read_text())
print("Nano preparation completed.", flush=True)
