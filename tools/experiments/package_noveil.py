"""Package without the veil / ghost-blob pruning (scratch test; package.py untouched)."""
import inspect, sys, textwrap
from pathlib import Path
import splattr.package as P
src = textwrap.dedent(inspect.getsource(P._opencv_to_opengl_ply))
old = "(~is_veil) & (~is_ghost_blob) & "
assert old in src
src = src.replace(old, "")
ns = {}
exec(compile(src, P.__file__ + ":noveil", "exec"), P.__dict__, ns)
P._opencv_to_opengl_ply = ns["_opencv_to_opengl_ply"]
P.package_world(Path(sys.argv[1]))
