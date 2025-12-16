import os
import requests
import sys

def download_file(url, dest_path):
    print(f"Starting download from {url}...")
    print(f"Destination: {dest_path}")
    
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_length = int(r.headers.get('content-length', 0))
            dl = 0
            with open(dest_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        dl += len(chunk)
                        f.write(chunk)
                        done = int(50 * dl / total_length)
                        sys.stdout.write(f"\r[{'=' * done}{' ' * (50-done)}] {dl/1024/1024:.2f} MB")
                        sys.stdout.flush()
        print("\nDownload complete!")
    except Exception as e:
        print(f"\nError downloading file: {e}")

if __name__ == "__main__":
    url = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt"
    dest = r"d:/BaiduNetdiskDownload/DiffusionForensics/checkpoints/256x256_diffusion_uncond.pt"
    download_file(url, dest)
