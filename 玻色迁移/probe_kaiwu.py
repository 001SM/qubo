# -*- coding: utf-8 -*-
"""打印 kaiwu 各子模块的真实 API 面（运行期枚举，不照文档猜）。"""
import kaiwu as kw
import inspect

print("kaiwu version:", getattr(kw, "__version__", None))
try:
    import importlib.metadata as md
    print("metadata version:", md.version("kaiwu"))
except Exception:
    pass

for modname in ("classical", "cim", "preprocess", "hobo", "core", "hybrid", "sampler", "common", "license"):
    try:
        m = __import__("kaiwu." + modname, fromlist=[modname])
        names = [n for n in dir(m) if not n.startswith("_")]
        print("\n=== kaiwu.%s ===" % modname)
        print("  attrs:", names)
    except Exception as e:
        print("\n=== kaiwu.%s === IMPORT FAIL: %s" % (modname, e))

# 关键函数签名
print("\n=== 关键签名 ===")
for mod, fn in (("kaiwu.core", "qubo_matrix_to_qubo_model"),
                ("kaiwu.classical", "SimulatedAnnealingOptimizer"),
                ("kaiwu.classical", "SimulatedAnnealingOptimize"),
                ("kaiwu.cim", "CIMOptimizer"),
                ("kaiwu.hobo", "HoboModel")):
    try:
        m = __import__(mod, fromlist=[fn])
        obj = getattr(m, fn)
        print("  %s.%s%s" % (mod, fn, inspect.signature(obj) if callable(obj) else " (class)"))
    except Exception as e:
        print("  %s.%s -> %s" % (mod, fn, e))
