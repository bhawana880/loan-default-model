"""Run the whole project in order. Takes about one minute."""
import pathlib
import subprocess
import sys

pathlib.Path("results").mkdir(exist_ok=True)
for step in ("step1_check_data.py", "step2_train.py", "step3_value.py", "check_results.py", "make_dashboard.py"):
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, step], check=True)
print("\nDone. Open dashboard/index.html in a browser.")
