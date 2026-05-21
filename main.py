from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter, Path
import io
import uvicorn
import torch
from pydantic.experimental.pipeline import transform
from torchvision import transforms
import torch.nn as nn
from torchvision.datasets import CIFAR10
from pathlib import Path
from PIL import Image
from fastapi import FastAPI


app = FastAPI()
check_cifar_router = APIRouter()



classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

class CifarClassifaction(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(

        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image

  transform = transforms.Compose([
      transforms.Resize((32, 32)),
      transforms.ToTensor(),
      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
  ])

BASE_DIR = Path(__file__).resolve().parent
model_path = 'model (1).pth'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CifarClassifaction()


try:
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("Модель ийгиликтүү жүктөлдү!")
except FileNotFoundError:
    print(f"Ката: {model_path} файлы табылган жок!")


@app.post("/predict")
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Файл бош")

        img = Image.open(io.BytesIO(image_data)).convert('RGB')

        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



app.include_router(check_cifar_router)



if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8000)

