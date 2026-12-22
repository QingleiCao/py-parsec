import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _noop import patch
patch(sys.argv[1], True, False)
