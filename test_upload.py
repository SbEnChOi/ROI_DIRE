import requests

url = 'http://127.0.0.1:5000/analyze'
files = {'image': open('d:/DIRE/uploads/cat4.jpg', 'rb')}

try:
    response = requests.post(url, files=files)
    print(response.json())
except Exception as e:
    print(e)
