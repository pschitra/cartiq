"""Smoke-test entrypoint + every page with AppTest, one subprocess per file."""
import glob, subprocess, sys

SNIPPET = """
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(r'{f}', default_timeout=600)
at.run()
if at.exception:
    for e in at.exception:
        print('EXC:', e.message)
        st = e.stack_trace
        print('\\n'.join(st) if isinstance(st, list) else st)
    raise SystemExit(1)
print('OK')
"""
files = ["app.py", "Home.py"] + sorted(glob.glob("pages/*.py"))
failed = 0
for f in files:
    r = subprocess.run([sys.executable, "-c", SNIPPET.format(f=f)],
                       capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0 and "OK" in r.stdout
    print(("PASS  " if ok else "FAIL  ") + f)
    if not ok:
        print(r.stdout[-3000:]); print(r.stderr[-1500:]); failed += 1
sys.exit(1 if failed else 0)
