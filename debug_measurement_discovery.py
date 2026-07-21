import re
import json
import xml.etree.ElementTree as ET
from pathlib import Path

hs_dir = Path("../260123 TPK039 co-culture SH/hs")

def scan_dir(hs_dir):
    print(f"Scanning {hs_dir}")
    if not hs_dir.exists():
        print("Dir not found!")
        return

    for p in sorted(hs_dir.iterdir()):
        if not p.is_dir():
            continue
        
        print(f"Checking {p.name}")
        
        # 1. Try .kw.txt
        kw_files = list(p.glob("*.kw.txt"))
        if kw_files:
            print(f"  Found kw file: {kw_files[0].name}")
            try:
                with open(kw_files[0], 'r') as f:
                    content = f.read()
                
                found_date = None
                date_match = re.search(r'"DATE"\s*:\s*"([^"]+)"', content)
                if date_match:
                     found_date = date_match.group(1)
                     print(f"  Regex DATE matched: {found_date}")
                else:
                    ts_match = re.search(r'^Timestamp\s+(.+)$', content, re.MULTILINE)
                    if ts_match:
                        found_date = ts_match.group(1)
                        print(f"  Timestamp line matched: {found_date}")
                    else:
                        print("  No date found in kw.txt")

                if found_date:
                    print("  -> ACCEPTED via kw.txt")
                    continue
            except Exception as e:
                print(f"  Error reading kw.txt: {e}")

        # 2. Index.xml
        idx_path = p / "Index.xml"
        if idx_path.exists():
            print("  Found Index.xml (skipped logic)")
        
        # 3. Folder Name
        TIMEPOINT_DIR_PATTERN = re.compile(r"^(\d+)(?:p(\d+))?h$", re.IGNORECASE)
        match = TIMEPOINT_DIR_PATTERN.match(p.name.lower())
        if match:
             print(f"  Folder name matched time pattern: {match.groups()}")
             print("  -> ACCEPTED via Folder Name")
        else:
             print("  Folder name DID NOT match time pattern")

scan_dir(hs_dir)
