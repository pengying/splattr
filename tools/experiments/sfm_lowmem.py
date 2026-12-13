"""Run `splattr sfm` with COLMAP feature extraction limited to a few threads (bounded read-ahead RAM).
Usage: sfm_lowmem.py SCENE [threads]"""
import sys
import pycolmap

_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 6
_orig = pycolmap.extract_features

def _extract(*a, extraction_options=None, **kw):
    if extraction_options is not None:
        extraction_options.num_threads = _threads
    print(f"[sfm_lowmem] feature extraction threads={_threads}", flush=True)
    return _orig(*a, extraction_options=extraction_options, **kw)

pycolmap.extract_features = _extract
from splattr.cli import main
sys.exit(main(["sfm", sys.argv[1]]))
