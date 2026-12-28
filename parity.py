"""Checks that HandNet.java and train.py agree on a model file."""
import struct, subprocess, sys, tempfile
import numpy as np
import train
data = open(sys.argv[1], "rb").read()
_, layers, classes = struct.unpack_from("<4sII", data)
p, params = 12 + classes * 4 + (classes + 3) // 4 * 4, []
for _ in range(layers):
    i, o = struct.unpack_from("<II", data, p); p += 8
    scale = np.frombuffer(data, "<f4", o, p); bias = np.frombuffer(data, "<f4", o, p + 4 * o); p += 8 * o
    params.append((np.frombuffer(data, np.int8, i * o, p).reshape(o, i) * scale[:, None], bias)); p = (p + i * o + 3) // 4 * 4
ink = [np.array([[10, 50], [90, 52]], np.float32), np.array([[50, 10], [48, 60], [40, 90]], np.float32)]
mine = train.forward(params, train.features(ink)[None])[-1][0]
with tempfile.TemporaryDirectory() as tmp:
    net = open("HandNet.java").read().replace("package com.alex.nhekey;", "").replace("public final class HandNet", "final class HandNet").replace("public HandNet(", "HandNet(")
    check = open("Check.java").read().replace("import com.alex.nhekey.HandNet;\n", "")
    imports = sorted({l for l in (net + check).splitlines() if l.startswith("import ")})
    body = lambda t: "\n".join(l for l in t.splitlines() if not l.startswith("import "))
    open(f"{tmp}/Check.java", "w").write("\n".join(imports) + "\n" + body(check) + "\n" + body(net))
    theirs = np.array(subprocess.check_output(["java", f"{tmp}/Check.java", sys.argv[1]], text=True).split(), float)
diff = np.abs(mine - theirs).max()
print("max difference", diff); assert diff < 1e-2
