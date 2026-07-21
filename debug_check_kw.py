import json
from pathlib import Path

target_dir = Path("../260123 TPK039 co-culture SH/hs/655bc67b-47b3-4f1c-9075-622006d81597")
kw_files = list(target_dir.glob("*.kw.txt"))
print(f"Found files: {kw_files}")

if kw_files:
    fpath = kw_files[0]
    print(f"Reading {fpath}")
    try:
        with open(fpath, 'r') as f:
            lines = f.readlines()
        
        print(f"First line: {lines[0]}")
        
        if lines[0].startswith("Version"):
            json_text = "".join(lines[1:])
        else:
            json_text = "".join(lines)
            
        data = json.loads(json_text)
        print("Parsed JSON successfully.")
        print(f"DATE: {data.get('DATE')}")
        print(f"NAME: {data.get('NAME')}")
    except Exception as e:
        print(f"Error: {e}")
