import os
import requests

BASE_URL = "http://3.108.8.61:8990"
DATASETS = ["train.jsonl", "val.jsonl", "test.jsonl"]
OUTPUT_DIR = "datasets"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_file(filename):
    url = f"{BASE_URL}/datasets/{filename}"
    output_path = os.path.join(OUTPUT_DIR, filename)
    print(f"Downloading {url} to {output_path}...")
    response = requests.get(url, stream=True)
    if response.status_ok if hasattr(response, 'status_ok') else response.status_code == 200:
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Successfully downloaded {filename}")
    else:
        print(f"Failed to download {filename}: HTTP {response.status_code}")

if __name__ == "__main__":
    for dataset in DATASETS:
        download_file(dataset)
