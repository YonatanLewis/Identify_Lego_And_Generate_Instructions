import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from tqdm import tqdm

from .config import MODELS_DIR, DEVICE, LR, NUM_EPOCHS, LABEL_SMOOTHING
from .model import LegoMultiTask
from .utils import make_part_only_loaders


def train_part_only():
    data_dir  = MODELS_DIR.parents[0] / "data"
    index_csv = data_dir / "real_index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(
            "Index not found. Run: python scripts/build_real_index_part_only.py"
        )
    print(f"Using index: {index_csv}")

    df = pd.read_csv(index_csv)
    if len(df) == 0:
        raise RuntimeError("real_index.csv is empty")

    df["part_num"] = df["part_num"].astype(str) #convert the part_num column to a string
    parts = sorted(df.part_num.unique())
    part2idx = {p: i for i, p in enumerate(parts)}

    print(f"Using device: {DEVICE}")
    print(f"Classes - parts: {len(parts)}")
    print(f"Total images: {len(df)}")

    train_loader, val_loader, _, _ = make_part_only_loaders(df, part2idx)

    model = LegoMultiTask(num_parts=len(parts), num_colors=1).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NUM_EPOCHS, eta_min=1e-6)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_acc = -1.0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        loss_sum = 0.0

        for x, y_part in tqdm(train_loader, desc=f"epoch {epoch}/{NUM_EPOCHS} train"):#batches
            x = x.to(DEVICE)
            y_part = y_part.to(DEVICE)

            opt.zero_grad()
            logits_part, _ = model(x)#logits_part is the output of the model
            loss = crit(logits_part, y_part)#also does softmax
            loss.backward()
            opt.step()

            loss_sum += loss.item() * x.size(0)

        scheduler.step()
        train_loss = loss_sum / len(train_loader.dataset)
        current_lr = scheduler.get_last_lr()[0]

        model.eval()
        y_true, y_pred, y_scores = [], [], [] #labels and probabilities
        with torch.no_grad():
            for x, y_part in tqdm(val_loader, desc=f"epoch {epoch}/{NUM_EPOCHS} val"):
                x = x.to(DEVICE)
                logits_part, _ = model(x)
                probs = torch.softmax(logits_part, dim=1).cpu().numpy()

                y_true.extend(y_part.numpy().tolist())
                y_pred.extend(logits_part.argmax(1).cpu().numpy().tolist())
                y_scores.extend(probs.tolist())

        acc1 = accuracy_score(y_true, y_pred) * 100.0
        acc5 = float("nan")
        if len(parts) >= 5:
            acc5 = top_k_accuracy_score(y_true, y_scores, k=5,
                                        labels=list(range(len(parts)))) * 100.0

        print(f"Epoch {epoch:02d}/{NUM_EPOCHS} | lr={current_lr:.2e} | loss={train_loss:.4f} | acc@1={acc1:.2f}% | acc@5={acc5:.2f}%")

        if acc1 > best_acc:
            best_acc = acc1
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state": model.state_dict(), "parts": parts},
                MODELS_DIR / "best_part_only.pt",
            )
            print(f"  -> Saved best model (acc@1={best_acc:.2f}%)")


if __name__ == "__main__":
    train_part_only()
