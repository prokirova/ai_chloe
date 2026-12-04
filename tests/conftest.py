"""Run every test in a throw-away home so the real ~/.dave and ~/DaveWorkspace are never touched."""
import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="dave-tests-")
os.environ["DAVE_HOME"] = os.path.join(_tmp, ".dave")
os.environ["DAVE_WORKDIR"] = os.path.join(_tmp, "workspace")
