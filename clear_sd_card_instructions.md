open new terminal
type python
then the below code to be pasted:
import requests

url = "http://192.168.4.1/storage/clearAll"

response = requests.post(
    url,
    params={"confirm": "ERASE_ECHO_DATA"},
    timeout=10
)

print(response.status_code)
print(response.text)