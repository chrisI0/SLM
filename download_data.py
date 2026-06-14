import os
import urllib.request

def download_dataset():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    filename = "input.txt"
    
    if os.path.exists(filename):
        print(f"Dataset already exists at: {os.path.abspath(filename)}")
        return
    
    print(f"Downloading Tiny Shakespeare dataset from {url}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"Successfully downloaded and saved as {filename}")
        print(f"File size: {os.path.getsize(filename) / 1024:.2f} KB")
    except Exception as e:
        print(f"Error downloading the dataset: {e}")
        print("Please check your internet connection or download it manually from the URL above.")

if __name__ == "__main__":
    download_dataset()
