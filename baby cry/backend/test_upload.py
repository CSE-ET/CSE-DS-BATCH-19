import requests
import os

url = "http://127.0.0.1:5000/upload"
# Pick a sample wav from validation_set
base = r"c:\\C desktop\\Baby_Cry_Recognition_by_BCRNet_Using_Transfer_Learning_and_Deep"
# Try belly_pain first
candidate = os.path.join(base, "validation_set", "belly_pain", "643D64AD-B711-469A-AF69-55C0D5D3E30F-1430138506-1.0-m-72-bp.wav")
if not os.path.exists(candidate):
    # Fallback: glob any wav
    import glob
    files = glob.glob(os.path.join(base, "validation_set", "*", "*.wav"))
    if files:
        candidate = files[0]
    else:
        raise SystemExit("No sample WAV found in validation_set")

with open(candidate, "rb") as f:
    files = {"file": (os.path.basename(candidate), f, "audio/wav")}
    resp = requests.post(url, files=files)
    print("Status:", resp.status_code)
    print("Body:")
    try:
        print(resp.json())
    except Exception:
        print(resp.text)
