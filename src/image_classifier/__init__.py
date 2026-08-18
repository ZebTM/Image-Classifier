import uvicorn

def main() -> None:
    uvicorn.run("image_classifier.main:app", host="127.0.0.1", port=8000, reload=True)