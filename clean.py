import shutil
from pathlib import Path

folders_to_remove = ["venv", ".venv", "__pycache__"]

for folder in folders_to_remove:
    for path in Path(".").rglob(folder):
        if path.is_dir():
            shutil.rmtree(path)
            print(f"Removed: {path}")

print("Cleanup completed!")