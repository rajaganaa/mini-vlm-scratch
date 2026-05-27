"""
Mini VLM — Built from Scratch
==============================
Architecture : CLIP ViT-B/32 (frozen) + Linear Projection + Custom Transformer LLM
Dataset      : COCO Captions (20k samples)
Epochs       : 3  |  Final loss ~1.17
GPU          : NVIDIA L4 (GCP)
Pipeline     : Same as LLaVA Stage 1
Author       : RajGana
HF Repo      : RajGana/mini-vlm-scratch
"""

import os
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel, get_cosine_schedule_with_warmup
from torch.optim import AdamW

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
CLIP_MODEL    = "openai/clip-vit-base-patch32"
OUTPUT_DIR    = "./mini-vlm-scratch"
HF_REPO       = "RajGana/mini-vlm-scratch"

# Architecture (matches README exactly)
VISION_DIM    = 512          # CLIP ViT-B/32 output
PROJ_DIM      = 384          # Projection → LLM dim
NUM_LAYERS    = 6            # Custom Transformer layers
NUM_HEADS     = 6            # Attention heads (384 / 6 = 64 head_dim)
FFN_DIM       = PROJ_DIM * 4
VOCAB_SIZE    = 30522        # BERT tokenizer vocab (standard for captioning)
MAX_SEQ_LEN   = 64

# Training
NUM_SAMPLES   = 20000
EPOCHS        = 3
BATCH_SIZE    = 32
LR            = 3e-4
WARMUP_RATIO  = 0.05
GRAD_CLIP     = 1.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


# ──────────────────────────────────────────────
# 1. Tokenizer (simple word-level for captions)
# ──────────────────────────────────────────────
from transformers import BertTokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
VOCAB_SIZE = tokenizer.vocab_size
PAD_ID  = tokenizer.pad_token_id
BOS_ID  = tokenizer.cls_token_id   # [CLS] as BOS
EOS_ID  = tokenizer.sep_token_id   # [SEP] as EOS


# ──────────────────────────────────────────────
# 2. Custom Transformer LLM Decoder
# ──────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.qkv  = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, cross_kv=None, mask=None):
        B, T, C = x.shape
        if cross_kv is not None:
            q = self.qkv(x)[:, :, :C]
            k, v = self.qkv(cross_kv)[:, :, C:C*2], self.qkv(cross_kv)[:, :, C*2:]
        else:
            qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q = q.reshape(B, T, C)
            k = k.reshape(B, T, C)
            v = v.reshape(B, T, C)

        q = q.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        attn  = (q @ k.transpose(-2, -1)) / scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(attn, dim=-1)
        out  = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        return self.proj(out)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(dim, num_heads)
        self.cross_attn = MultiHeadAttention(dim, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, visual_tokens, causal_mask=None):
        # Causal self-attention
        x = self.norm1(x + self.drop(self.self_attn(x, mask=causal_mask)))
        # Cross-attention over visual tokens
        x = self.norm2(x + self.drop(self.cross_attn(x, cross_kv=visual_tokens)))
        # FFN
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x


class MiniVLM(nn.Module):
    """
    CLIP (frozen) → Linear Projection → Custom 6-layer Transformer → Caption tokens
    """
    def __init__(self):
        super().__init__()

        # Vision encoder — CLIP ViT-B/32, frozen
        self.clip = CLIPModel.from_pretrained(CLIP_MODEL)
        for p in self.clip.parameters():
            p.requires_grad = False

        # Projection: 512 → 384
        self.vision_proj = nn.Linear(VISION_DIM, PROJ_DIM)

        # Token embedding + positional encoding
        self.token_embed = nn.Embedding(VOCAB_SIZE, PROJ_DIM)
        self.pos_embed   = nn.Embedding(MAX_SEQ_LEN, PROJ_DIM)

        # Custom Transformer decoder (6 layers, 384 dim)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(PROJ_DIM, NUM_HEADS, FFN_DIM)
            for _ in range(NUM_LAYERS)
        ])

        self.norm    = nn.LayerNorm(PROJ_DIM)
        self.lm_head = nn.Linear(PROJ_DIM, VOCAB_SIZE)

    def encode_image(self, pixel_values):
        """Extract CLIP visual features and project to LLM dim."""
        with torch.no_grad():
            vision_out = self.clip.vision_model(pixel_values=pixel_values)
            # Use patch tokens (excluding CLS): [B, 196, 768] → pool → [B, 512]
            img_feat = self.clip.visual_projection(
                vision_out.last_hidden_state[:, 0, :]  # CLS token
            )  # [B, 512]
        visual_tokens = self.vision_proj(img_feat).unsqueeze(1)  # [B, 1, 384]
        return visual_tokens

    def forward(self, pixel_values, input_ids, labels=None):
        B, T = input_ids.shape

        # Visual tokens
        visual_tokens = self.encode_image(pixel_values)  # [B, 1, 384]

        # Text embeddings
        pos   = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x     = self.token_embed(input_ids) + self.pos_embed(pos)

        # Causal mask
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)

        # Decoder
        for layer in self.layers:
            x = layer(x, visual_tokens, causal_mask)

        x      = self.norm(x)
        logits = self.lm_head(x)  # [B, T, vocab]

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.reshape(-1, VOCAB_SIZE),
                labels.reshape(-1)
            )
        return logits, loss


# ──────────────────────────────────────────────
# 3. Dataset — COCO Captions
# ──────────────────────────────────────────────
clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

class COCOCaptionDataset(Dataset):
    def __init__(self, hf_dataset):
        self.data = hf_dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample  = self.data[idx]
        image   = sample["image"].convert("RGB")
        caption = sample["sentences_raw"][0] if isinstance(
            sample["sentences_raw"], list) else sample["sentences_raw"]

        # CLIP image preprocessing
        pixel_values = clip_processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # Tokenise caption
        tokens = tokenizer(
            caption,
            max_length=MAX_SEQ_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = tokens["input_ids"].squeeze(0)

        # Labels: shift by 1 (predict next token), mask padding
        labels = input_ids.clone()
        labels[labels == PAD_ID] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids"   : input_ids[:-1],   # [0..T-2] as input
            "labels"      : labels[1:],        # [1..T-1] as target
        }


print("Loading COCO Captions dataset...")
raw = load_dataset("HuggingFaceM4/COCO", split="train")
raw = raw.shuffle(seed=42).select(range(NUM_SAMPLES))

split   = raw.train_test_split(test_size=0.05, seed=42)
train_ds = COCOCaptionDataset(split["train"])
eval_ds  = COCOCaptionDataset(split["test"])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
eval_loader  = DataLoader(eval_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
print(f"Train: {len(train_ds)} | Eval: {len(eval_ds)}")


# ──────────────────────────────────────────────
# 4. Training Loop
# ──────────────────────────────────────────────
model     = MiniVLM().to(DEVICE)
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=0.01)

total_steps   = len(train_loader) * EPOCHS
warmup_steps  = int(total_steps * WARMUP_RATIO)
scheduler     = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

print(f"\nTrainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print(f"Total steps: {total_steps} | Warmup: {warmup_steps}\n")

best_eval_loss = float("inf")

for epoch in range(1, EPOCHS + 1):
    # ── Train ──
    model.train()
    train_loss = 0.0
    for step, batch in enumerate(train_loader, 1):
        pixel_values = batch["pixel_values"].to(DEVICE)
        input_ids    = batch["input_ids"].to(DEVICE)
        labels       = batch["labels"].to(DEVICE)

        _, loss = model(pixel_values, input_ids, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        train_loss += loss.item()
        if step % 50 == 0:
            avg = train_loss / step
            print(f"Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {avg:.4f}")

    avg_train = train_loss / len(train_loader)

    # ── Eval ──
    model.eval()
    eval_loss = 0.0
    with torch.no_grad():
        for batch in eval_loader:
            pixel_values = batch["pixel_values"].to(DEVICE)
            input_ids    = batch["input_ids"].to(DEVICE)
            labels       = batch["labels"].to(DEVICE)
            _, loss = model(pixel_values, input_ids, labels)
            eval_loss += loss.item()
    avg_eval = eval_loss / len(eval_loader)

    print(f"\n✅ Epoch {epoch} complete — Train loss: {avg_train:.4f} | Eval loss: {avg_eval:.4f}\n")

    # Save checkpoint
    ckpt_path = os.path.join(OUTPUT_DIR, f"vlm_epoch{epoch - 1}.pt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved: {ckpt_path}")

    if avg_eval < best_eval_loss:
        best_eval_loss = avg_eval
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "vlm_best.pt"))


# ──────────────────────────────────────────────
# 5. Inference — Generate a Caption
# ──────────────────────────────────────────────
@torch.no_grad()
def generate_caption(image_path, max_new_tokens=40):
    model.eval()
    image = Image.open(image_path).convert("RGB")
    pixel_values = clip_processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)

    input_ids = torch.tensor([[BOS_ID]], device=DEVICE)

    for _ in range(max_new_tokens):
        logits, _ = model(pixel_values, input_ids)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        input_ids  = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == EOS_ID:
            break

    caption = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    return caption


if __name__ == "__main__":
    print("\n--- Inference Test ---")
    # generate_caption("test_image.jpg")
    print("Model trained! Use generate_caption('your_image.jpg') to test.")
    print(f"Push to HF: huggingface-cli upload {HF_REPO} {OUTPUT_DIR}")
