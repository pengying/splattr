import os, sys, inspect, textwrap
os.environ["PATCH_DBDEPTH"] = "1"
sys.argv = ["x", "--help"]
src = open("/tmp/claude-1000/s/182437589467/scratchpad/train_patched.py").read()
src = src.split("from splattr.cli import main")[0]
exec(compile(src, "tp", "exec"), {"__name__": "chk", "__file__": "/tmp/claude-1000/s/182437589467/scratchpad/train_patched.py"})
