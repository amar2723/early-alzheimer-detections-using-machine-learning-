# test_open.py
import os
f = os.path.abspath(os.path.join("models","alzheimer_model.h5"))
print("Path:", f)
print("Exists:", os.path.exists(f))
try:
    with open(f, "rb") as fh:
        print("Opened OK, first 8 bytes:", fh.read(8))
except Exception as e:
    print("Open error:", type(e).__name__, str(e))
