"""OFFLINE proof: is_request_too_large never returns for an exception chain that loops and holds no 413."""
import sys,faulthandler;sys.path.insert(0,".")
from src.tasks.legal_research import is_request_too_large
a,b=RuntimeError("Rate limit reached (429)"),RuntimeError("wrapped")
print("no loop:",is_request_too_large(a))
a.__cause__,b.__cause__=b,a
faulthandler.dump_traceback_later(3,exit=True)
print("looping chain:",is_request_too_large(a))
