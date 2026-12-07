import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from fastapi import FastAPI, UploadFile, File

CLASS_NAMES = ["cat", "dog"]   # same order as in our dataset: 0 = cat, 1 = dog
IMG_SIZE = 128

# Exactly the same preparation as the test photos in our notebook
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
plain_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Build the same model shape as in Colab: ResNet18 with a 2-output last layer.
# weights=None because we don't need the ImageNet weights: we load our own trained weights next.
model = models.resnet18(weights=None)
model.fc = nn.Linear(512, 2)

# Load our trained weights. map_location="cpu" because they were saved on Colab's GPU
# and a normal laptop may not have one.
model.load_state_dict(torch.load("resnet_cats_dogs.pth", map_location="cpu"))
model.eval()   # evaluation mode, because we only predict, never train here

app = FastAPI(title="Cats vs Dogs API")


# GET / : a simple check that the API is running
@app.get("/")
def home():
    return {"message": "Cats vs Dogs API is running. Open /docs to try it."}


# POST /predict : send a photo, get back the answer as JSON
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    # Open the uploaded file as a picture, RGB because some photos have 1 or 4 channels
    image = Image.open(file.file).convert("RGB")

    # Prepare it like the test photos and add a batch dimension: (3,128,128) -> (1,3,128,128)
    tensor = plain_transform(image).unsqueeze(0)

    with torch.no_grad():                               # no training, so no gradients
        probs = torch.softmax(model(tensor), dim=1)[0]  # scores -> probabilities

    prediction = CLASS_NAMES[probs.argmax().item()]
    return {
        "prediction": prediction,
        "cat": round(probs[0].item(), 3),
        "dog": round(probs[1].item(), 3),
    }