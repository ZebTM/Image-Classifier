from fastapi import FastAPI, UploadFile, Request, Depends, File
from fastapi.concurrency import asynccontextmanager
from fastapi.responses import FileResponse
from image_classifier.model import predict

ml_models = {}

def get_model(request: Request):
    return request.app.state.model


@asynccontextmanager
async def lifespan(app: FastAPI):
    from torchvision.models import resnet50, ResNet50_Weights
    weights = ResNet50_Weights.IMAGENET1K_V2
    ml_models["classifier"] = resnet50(weights=weights).eval()
    print("Model loaded.")
    yield
    ml_models.clear()  # cleanup on shutdown

app = FastAPI(lifespan=lifespan)


@app.get("/")
async def read_root():
    return {"message": "Welcome to the Image Classifier API!"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile, model = Depends(get_model)):
    try:
        image_bytes = await file.read()
        result = predict(image_bytes, model)
        return {"predictions": result}
    except Exception as e:
        return {"error": str(e)}
    

@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile], model = Depends(get_model)):
    image_bytes_list = []
    for file in files:
        image_bytes = await file.read()
        image_bytes_list.append(image_bytes)
    results = [predict(image_bytes, model) for image_bytes in image_bytes_list]
    return {"predictions": results}


@app.get("/metadata")
async def metadata():
    return {"message": "Metadata endpoint"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/favicon.ico")
async def favicon():
    return FileResponse("src/image_classifier/favicon.ico")