import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(BASE_DIR, "data", "raw")

print("Looking in:", data_dir)
print("Exists:", os.path.exists(data_dir))
print()

if os.path.exists(data_dir):
    for root, dirs, files in os.walk(data_dir):
        wavs = [f for f in files if f.endswith(".wav")]
        if wavs:
            print(f"Folder: {root}")
            for f in wavs[:3]:
                print(f"  {f}")
            print(f"  ... ({len(wavs)} total .wav files)")
            break
else:
    print("DATA FOLDER DOES NOT EXIST")
    print("Contents of BASE_DIR:")
    for item in os.listdir(BASE_DIR):
        print(" ", item)