"""Download pinned revisions into /models/<name>; files that are already there and correct are kept."""
import sys
from huggingface_hub import snapshot_download
for repo, rev in zip(sys.argv[1::2], sys.argv[2::2]):
    print(snapshot_download(repo, revision=rev, local_dir='/models/' + repo.split('/')[1]), flush=True)
