import os, subprocess, sys
for f in ("light-barriers.py", "flush-keeps-version.py"): subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), f), sys.argv[1]])
