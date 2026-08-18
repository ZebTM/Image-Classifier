import requests

with open("./images/bigDog.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": f}
    )

print(response.json())


with open("./images/test.png", "rb") as f:
    response2 = requests.post(
        "http://localhost:8000/predict",
        files={"file": f}
    )

print("Broke image: " + str(response2.json()))