import torch

ckpt = torch.load("models/best_part_only.pt", map_location="cpu")
parts = ckpt["parts"]
print("num classes:", len(parts))
print("3001 in classes:", "3001" in parts)
if "3001" in parts:
    print("index of 3001:", parts.index("3001"))
