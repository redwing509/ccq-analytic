"""Generate the golden outputs from the original Python (ccq package on PYTHONPATH). Run on mail
(numpy 2.4.4, glibc 2.39): python3 gen.py CCQ_PARENT_DIR OUT_DIR"""
import json, os, subprocess, sys, glob
par, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONPATH=par)
here = os.path.dirname(os.path.abspath(__file__))
for sp in sorted(glob.glob(os.path.join(here, "specs", "*.json"))):
    name = os.path.basename(sp)[:-5]
    if name.startswith("lm_"):
        code = r'''
import json,sys
from ccq.layered_mie import layered_mie_qabs, layered_sphere_cross_section
s=json.load(open(sys.argv[1]))
m=[complex(*x) for x in s["m"]]
if "radii_m" in s:
    r=layered_sphere_cross_section(s["k0"],s["radii_m"],m,s.get("s0",1.0))
else:
    q=layered_mie_qabs(s["x_radii"],m); r={"Qext":q[0],"Qabs":q[1],"Qsca":q[2]}
print(json.dumps(r,indent=1))
'''
        res = subprocess.run([sys.executable, "-c", code, sp], env=env, capture_output=True, text=True, check=True)
        open(os.path.join(out, name + ".out.json"), "w").write(res.stdout)
    else:
        o = os.path.join(out, name + ".json")
        subprocess.run([sys.executable, "-m", "ccq.run", sp, o], env=env, check=True)
