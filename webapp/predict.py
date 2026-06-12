import os
import torch
from torchvision import transforms
from PIL import Image, ImageOps

from src.model import LegoMultiTask


class PadToSquare:
    def __init__(self, fill=255):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        size = max(w, h)
        pad_left = (size - w) // 2
        pad_top = (size - h) // 2
        pad_right = size - w - pad_left
        pad_bottom = size - h - pad_top
        return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill)


class PartPredictor:
    def __init__(self, project_root: str, ckpt_relpath: str = "models/best_part_only.pt", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        ckpt_path = os.path.join(project_root, ckpt_relpath)#get the path to the model 
        ckpt = torch.load(ckpt_path, map_location=self.device)#load the model weights
        self.parts = ckpt["parts"] #get parts

        self.model = LegoMultiTask(num_parts=len(self.parts), num_colors=1).to(self.device) #create the model
        self.model.load_state_dict(ckpt["model_state"]) #load the models weights
        self.model.eval()

        self.transform = transforms.Compose([
            PadToSquare(fill=128),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def predict_topk(self, pil_image: Image.Image, k: int = 5):
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB") #convert the image to RGB

        x = self.transform(pil_image).unsqueeze(0).to(self.device)

        logits_part, _ = self.model(x)
        probs = torch.softmax(logits_part, dim=1)[0]

        k = min(k, probs.numel())
        topk = torch.topk(probs, k=k)
        return [(self.parts[i], float(p)) for p, i in zip(topk.values.tolist(), topk.indices.tolist())] 
        #return the top k parts and their probabilities
