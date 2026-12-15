"""Upload the 2026-12-15 exports to the PRIVATE HF repo oyekamal/phonics-models, from spark. Token comes in the HF_TOKEN env var, passed over stdin by the caller (never stored on spark, never printed):
   ssh spark 'read -r T; HF_TOKEN=$T ~/kamal/phonics-model/.venv-a/bin/python -I hf_upload_2026-12-15.py' < ~/.cache/huggingface/token
Needs on spark: ~/kamal/phonics-model/hf_stage/{listener,speaker} and HF_README_2026-12-15.md next to this script."""
import os, sys
from huggingface_hub import HfApi
R = "oyekamal/phonics-models"; api = HfApi(token=os.environ["HF_TOKEN"]); S = os.path.expanduser("~/kamal/phonics-model"); H = os.path.dirname(os.path.abspath(__file__))
info = api.model_info(R)
if not info.private: sys.exit("REPO IS NOT PRIVATE: stop")
print("private:", info.private)
api.upload_folder(repo_id=R, folder_path=f"{S}/hf_stage/listener", path_in_repo="listener", commit_message="listener/tiny: run F and X1, 3 MB ONNX (machine-scored)")
api.upload_folder(repo_id=R, folder_path=f"{S}/hf_stage/speaker", path_in_repo="speaker", commit_message="speaker/tiny_r9_public: j9pub export")
I = f"{S}/round2"
api.upload_file(repo_id=R, path_or_fileobj=open(f"{H}/internal_README.md", "rb"), path_in_repo="internal/README.md", commit_message="internal/README: INTERNAL ONLY")
api.upload_file(repo_id=R, path_or_fileobj=f"{I}/speaker_r9/ck/j9int.pt", path_in_repo="internal/speaker_j9int/j9int.pt", commit_message="internal: j9int speaker checkpoint (INTERNAL ONLY)")
for f, d in (("runs/T2_12/final.pt", "final.pt"), ("runs/v8_T2_12_2000/verifier.pt", "verifier.pt"), ("preds/calib_v8_T2_12_2000.json", "calib_v8_T2_12_2000.json")):
    api.upload_file(repo_id=R, path_or_fileobj=f"{I}/listener_v8/{f}", path_in_repo=f"internal/listener_v8_teacher/{d}", commit_message="internal: listener v8 teacher T2_12 (INTERNAL ONLY)")
old = open(api.hf_hub_download(R, "README.md", force_download=True)).read()
if "## Update 2026-12-15" not in old:
    api.upload_file(repo_id=R, path_or_fileobj=(old.rstrip("\n") + "\n" + open(f"{H}/HF_README_2026-12-15.md").read()).encode(), path_in_repo="README.md", commit_message="README: 2026-12-15 sections")
for f in sorted(api.list_repo_tree(R, recursive=True), key=lambda x: x.path):
    if f.path.startswith(("listener/tiny", "speaker/tiny_r9", "internal")) or f.path == "README.md": print(f.path, getattr(f, "size", None))
