import sys, os, shutil, subprocess, json, re, tempfile
src = sys.argv[1]            # katalog projektu (kopia)
out = sys.argv[2]
orig = open(os.path.join(src, "expert_system.py"), encoding="utf8").read()
# lista mutantow: (opis, stary_fragment, nowy_fragment)
M = [
 # R1: temperature > 80 or current > 19
 ("R1 T>80 -> T>=80", 'x["temperature"] > 80', 'x["temperature"] >= 80'),
 ("R1 T>80 -> T>81", 'x["temperature"] > 80', 'x["temperature"] > 81'),
 ("R1 T>80 -> T>75", 'x["temperature"] > 80', 'x["temperature"] > 75'),
 ("R1 T>80 -> T<80", 'x["temperature"] > 80', 'x["temperature"] < 80'),
 ("R1 I>19 -> I>=19", 'x["current"] > 19', 'x["current"] >= 19'),
 ("R1 I>19 -> I>20", 'x["current"] > 19', 'x["current"] > 20'),
 ("R1 I>19 -> I>15", 'x["current"] > 19', 'x["current"] > 15'),
 ("R1 or -> and", 'x["temperature"] > 80 or x["current"] > 19', 'x["temperature"] > 80 and x["current"] > 19'),
 ("R1 certainty 0.92 -> 0.5", 'fault=1, certainty=0.92', 'fault=1, certainty=0.5'),
 ("R1 certainty 0.92 -> 0.97", 'fault=1, certainty=0.92', 'fault=1, certainty=0.97'),
 # R2: vibration > 5.5 and temperature > 65
 ("R2 V>5.5 -> V>=5.5", 'x["vibration"] > 5.5', 'x["vibration"] >= 5.5'),
 ("R2 V>5.5 -> V>6", 'x["vibration"] > 5.5', 'x["vibration"] > 6'),
 ("R2 V>5.5 -> V>5", 'x["vibration"] > 5.5', 'x["vibration"] > 5'),
 ("R2 V>5.5 -> V<5.5", 'x["vibration"] > 5.5', 'x["vibration"] < 5.5'),
 ("R2 T>65 -> T>=65", 'x["temperature"] > 65', 'x["temperature"] >= 65'),
 ("R2 T>65 -> T>66", 'x["temperature"] > 65', 'x["temperature"] > 66'),
 ("R2 T>65 -> T>60", 'x["temperature"] > 65', 'x["temperature"] > 60'),
 ("R2 and -> or", 'x["vibration"] > 5.5 and x["temperature"] > 65', 'x["vibration"] > 5.5 or x["temperature"] > 65'),
 ("R2 certainty 0.8 -> 0.5", 'fault=2, certainty=0.8', 'fault=2, certainty=0.5'),
 ("R2 certainty 0.8 -> 0.99", 'fault=2, certainty=0.8', 'fault=2, certainty=0.99'),
 # R3: vibration < 4.8 and pressure < 3
 ("R3 V<4.8 -> V<=4.8", 'x["vibration"] < 4.8', 'x["vibration"] <= 4.8'),
 ("R3 V<4.8 -> V<4.5", 'x["vibration"] < 4.8', 'x["vibration"] < 4.5'),
 ("R3 V<4.8 -> V<5.5", 'x["vibration"] < 4.8', 'x["vibration"] < 5.5'),
 ("R3 V<4.8 -> V>4.8", 'x["vibration"] < 4.8', 'x["vibration"] > 4.8 and x["vibration"] < 99'),
 ("R3 P<3 -> P<=3", 'x["pressure"] < 3', 'x["pressure"] <= 3'),
 ("R3 P<3 -> P<2.5", 'x["pressure"] < 3', 'x["pressure"] < 2.5'),
 ("R3 P<3 -> P<3.5", 'x["pressure"] < 3', 'x["pressure"] < 3.5'),
 ("R3 and -> or", 'x["vibration"] < 4.8 and x["pressure"] < 3', 'x["vibration"] < 4.8 or x["pressure"] < 3'),
 ("R3 certainty 0.7 -> 0.99", 'fault=3, certainty=0.7', 'fault=3, certainty=0.99'),
 # R4: vibration > 4.8 and pressure < 4.5
 ("R4 V>4.8 -> V>=4.8", 'x["vibration"] > 4.8 and', 'x["vibration"] >= 4.8 and'),
 ("R4 V>4.8 -> V>5.5", 'x["vibration"] > 4.8 and', 'x["vibration"] > 5.5 and'),
 ("R4 V>4.8 -> V>4", 'x["vibration"] > 4.8 and', 'x["vibration"] > 4 and'),
 ("R4 P<4.5 -> P<=4.5", 'x["pressure"] < 4.5', 'x["pressure"] <= 4.5'),
 ("R4 P<4.5 -> P<4", 'x["pressure"] < 4.5', 'x["pressure"] < 4'),
 ("R4 P<4.5 -> P<5", 'x["pressure"] < 4.5', 'x["pressure"] < 5'),
 ("R4 and -> or", 'x["vibration"] > 4.8 and x["pressure"] < 4.5', 'x["vibration"] > 4.8 or x["pressure"] < 4.5'),
 ("R4 certainty 0.95 -> 0.5", 'fault=4, certainty=0.95', 'fault=4, certainty=0.5'),
 ("R4 features '' -> pressure", '["vibration", ""]', '["vibration", "pressure"]'),
 # logika silnika
 ("domyslna klasa 0 -> 1", 'return 0', 'return 1'),
 ("max -> min", 'max(matching_rules', 'min(matching_rules'),
 ("fault R3 3 -> 4", 'fault=3', 'fault=4'),
]
res = []
for desc, old, new in M:
    cnt = orig.count(old)
    if cnt != 1:
        res.append({"desc": desc, "status": f"SKIP(count={cnt})"}); continue
    d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(out)))
    shutil.copytree(src, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "mutants"))
    open(os.path.join(d, "expert_system.py"), "w", encoding="utf8").write(orig.replace(old, new))
    env = dict(os.environ, MPLBACKEND="Agg")
    # (a) tylko testy modulu, (b) cale testy
    ra = subprocess.run([sys.executable, "-m", "pytest", "tests/expert_system_test.py", "-q", "-x", "-p", "no:cacheprovider"], cwd=d, env=env, capture_output=True, text=True)
    killed_a = ra.returncode != 0
    if killed_a:
        killed_b = True
    else:
        rb = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-x", "-p", "no:cacheprovider"], cwd=d, env=env, capture_output=True, text=True)
        killed_b = rb.returncode != 0
    res.append({"desc": desc, "killed_module_tests": killed_a, "killed_all_tests": killed_b})
    shutil.rmtree(d)
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
k = sum(1 for r in res if r.get("killed_all_tests")); t = sum(1 for r in res if "killed_all_tests" in r)
print(k, t)
for r in res:
    if not r.get("killed_all_tests", True) or "status" in r: print("SURVIVED/SKIP:", r)