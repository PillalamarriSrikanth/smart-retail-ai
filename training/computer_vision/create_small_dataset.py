from pathlib import Path
import shutil

# -----------------------------
# Project Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    PROJECT_ROOT
    / "data"
    / "faces"
    / "lfw"
    / "lfw-deepfunneled"
)

DESTINATION = (
    PROJECT_ROOT
    / "data"
    / "faces"
    / "lfw-small"
)

DESTINATION.mkdir(parents=True, exist_ok=True)

people = []

# Count images for every person
for person in SOURCE.iterdir():

    if not person.is_dir():
        continue

    count = len(list(person.glob("*.jpg")))

    people.append((person.name, count))

# Sort by number of images
people.sort(key=lambda x: x[1], reverse=True)

TOP_K = 20

print(f"\nCreating dataset with top {TOP_K} people...\n")

for name, count in people[:TOP_K]:

    print(f"{name:30} {count} images")

    src = SOURCE / name
    dst = DESTINATION / name

    if dst.exists():
        shutil.rmtree(dst)

    shutil.copytree(src, dst)

print("\nDone!")
print(f"Dataset created at:\n{DESTINATION}")