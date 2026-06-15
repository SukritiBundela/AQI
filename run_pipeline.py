import subprocess
import sys
import os
from pathlib import Path

BASE = Path(__file__).parent 

steps = [
    ("Collecting data from OpenAQ API", "scripts/01_collect_aqi_data.py"),
    ("Cleaning & transforming data",    "scripts/02_clean_transform.py"),
    ("Loading into SQLite",             "scripts/03_load_to_sql.py"),
    ("Running EDA & saving charts",     "scripts/04_eda_analysis.py"),
    ("Training ML model",               "scripts/05_model.py"),
]

for label, script in steps:
    print(f"\n{'─'*50}\n▶  {label}\n{'─'*50}")
    result = subprocess.run(
        [sys.executable, str(BASE / script)],
        cwd=str(BASE),        
    )
    if result.returncode != 0:
        print(f"\n Step failed: {label}")
        print(f"   Fix the error above, then re-run: python run_pipeline.py")
        sys.exit(1)

print("\n Pipeline complete!")
print("   Launch dashboard: streamlit run Dashboard/app.py")