from huggingface_hub import snapshot_download

# This downloads all files in the repository to your local cache directory
local_dir = snapshot_download(repo_id="zheedong/CMU-2025-LSMA")
print(f"Repository downloaded to: {local_dir}")
