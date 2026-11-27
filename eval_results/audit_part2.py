import os
import sys
import hashlib
import glob
from collections import defaultdict
import re

def get_file_hash(path, block_size=65536):
    hasher = hashlib.md5()
    try:
        with open(path, 'rb') as f:
            buf = f.read(block_size)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(block_size)
        return hasher.hexdigest()
    except OSError:
        return None

def audit_duplicates():
    print("=== COMPUTING HASHES FOR FILES IN BTP (SKIPPING RAW 8.7GB SERAPHIM DATASET) ===")
    hash_to_files = defaultdict(list)
    file_count = 0
    
    # Exclude massive external raw dataset & cache
    skip_dirs = {'.git', '.vscode', 'seraphim-drone-dataset', '__pycache__', '.ultralytics'}

    for root, dirs, files in os.walk('.'):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            fp = os.path.normpath(os.path.join(root, f))
            try:
                sz = os.path.getsize(fp)
                if sz == 0:
                    continue
                h = get_file_hash(fp)
                if h:
                    hash_to_files[(h, sz)].append(fp)
                file_count += 1
            except OSError:
                pass

    print(f"Hashed {file_count} files.")
    
    duplicates = {k: v for k, v in hash_to_files.items() if len(v) > 1}
    print(f"Found {len(duplicates)} duplicate groups.")
    return duplicates

def audit_runs():
    print("\n=== AUDITING RUNS DIRECTORY ===")
    if not os.path.exists("runs"):
        print("No runs/ directory.")
        return
    for root, dirs, files in os.walk("runs"):
        # Check subdirectories
        for d in dirs:
            dp = os.path.normpath(os.path.join(root, d))
            # Depth 2 or 3
            rel = os.path.relpath(dp, "runs")
            parts = rel.split(os.sep)
            if len(parts) <= 3:
                sz = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dp) for f in fs)
                print(f"runs/{rel}: {sz/(1024*1024):.2f} MB")

def audit_keep_scripts_dependencies():
    print("\n=== AUDITING SCRIPT DEPENDENCIES ===")
    py_files = sorted(glob.glob("*.py") + glob.glob("eval_results/*.py"))
    
    file_pattern = re.compile(r'["\']([a-zA-Z0-9_\-/\\]+\.(?:pt|csv|mp4|jpg|png|yaml|txt|json))["\']')
    
    script_deps = defaultdict(set)
    for pf in py_files:
        try:
            with open(pf, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                matches = file_pattern.findall(content)
                for m in matches:
                    clean_m = m.replace('\\', '/')
                    if not clean_m.startswith('http') and not clean_m.startswith('metrics/'):
                        script_deps[pf].add(clean_m)
        except OSError:
            pass

    for pf, deps in sorted(script_deps.items()):
        print(f"\n{pf}:")
        for d in sorted(deps):
            exists = os.path.exists(d)
            print(f"  -> {d} [{'EXISTS' if exists else 'MISSING/DYNAMIC'}]")

if __name__ == "__main__":
    audit_runs()
    audit_keep_scripts_dependencies()
    dups = audit_duplicates()
    
    print("\n=== DUPLICATE GROUPS (SIZE > 1 KB) ===")
    for (h, sz), files in sorted(dups.items(), key=lambda x: x[0][1], reverse=True):
        if sz >= 1024:
            print(f"\nHash: {h} | Size: {sz/(1024*1024):.4f} MB ({sz} bytes)")
            for f in files:
                print(f"  {f}")
