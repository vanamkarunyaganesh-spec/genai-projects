import requests

response = requests.get("https://jsonplaceholder.typicode.com/posts/1000")

print(response.status_code)
print(response.text)