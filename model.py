import os
os.environ['LIBGL_ALWAYS_INDIRECT'] = '1'  # Disable OpenGL for headless environment

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import base64
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 380

# ── Model architecture (must match training exactly) ──
class GlaucomaModel(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.branch1 = timm.create_model(
            "efficientnet_b2.ra_in1k", pretrained=False,
            num_classes=0, global_pool="avg"
        )
        self.branch2 = timm.create_model(
            "efficientnet_b0.ra_in1k", pretrained=False,
            num_classes=0, global_pool="avg"
        )
        combined = self.branch1.num_features + self.branch2.num_features
        self.classifier = nn.Sequential(
            nn.Linear(combined, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        f1        = self.branch1(x)
        h, w      = x.shape[2], x.shape[3]
        crop_size = int(min(h, w) * 0.40)
        cy, cx    = h // 2, w // 2
        x_crop    = x[
            :, :,
            cy - crop_size//2 : cy + crop_size//2,
            cx - crop_size//2 : cx + crop_size//2
        ]
        x_crop = F.interpolate(x_crop, size=(224, 224), mode="bilinear", align_corners=False)
        f2 = self.branch2(x_crop)
        return self.classifier(torch.cat([f1, f2], dim=1))


# ── Preprocessing ──
def ben_graham(img, sigmaX=10):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)

def circle_crop(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w//2, h//2), min(h, w)//2, 255, -1)
    return cv2.bitwise_and(img, img, mask=mask)

val_transforms = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

tta_transforms = [
    val_transforms,
    A.Compose([A.HorizontalFlip(p=1.0),
               A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), ToTensorV2()]),
    A.Compose([A.VerticalFlip(p=1.0),
               A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), ToTensorV2()]),
    A.Compose([A.Rotate(limit=15, p=1.0),
               A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), ToTensorV2()]),
    A.Compose([A.CLAHE(clip_limit=3.0, p=1.0),
               A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), ToTensorV2()]),
    A.Compose([A.RandomBrightnessContrast(0.1, 0.1, p=1.0),
               A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), ToTensorV2()]),
]

OPTIMAL_THRESHOLD = 0.614


def load_model(weights_path: str) -> GlaucomaModel:
    model      = GlaucomaModel(dropout=0.4).to(DEVICE)
    checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print(f"✅ Glaucoma model loaded on {DEVICE}")
    return model


def predict(model: GlaucomaModel, img_bgr: np.ndarray) -> dict:
    # Preprocess
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    img = circle_crop(img)
    img = ben_graham(img)   # returns RGB

    # TTA predictions
    probs = []
    with torch.no_grad():
        for tfm in tta_transforms:
            tensor = tfm(image=img.copy())["image"].unsqueeze(0).to(DEVICE)
            if DEVICE.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = model(tensor).squeeze(1)
            else:
                out = model(tensor).squeeze(1)
            probs.append(torch.sigmoid(out).float().item())

    prob = float(np.mean(probs))
    std  = float(np.std(probs))

    # GradCAM
    cam           = GradCAM(model=model, target_layers=[model.branch1.conv_head])
    tensor        = val_transforms(image=img.copy())["image"].unsqueeze(0).to(DEVICE)
    grayscale_cam = cam(input_tensor=tensor)[0]
    cam_overlay   = show_cam_on_image(img.astype(np.float32) / 255.0, grayscale_cam, use_rgb=True)

    # Encode images as base64
    def to_b64(rgb_img):
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

    preprocessed_b64 = to_b64(img)
    gradcam_b64      = to_b64(cam_overlay)

    # Verdict
    if prob >= 0.65:
        verdict    = "Glaucoma suspect"
        confidence = "High"
        action     = "Immediate referral — ophthalmologist review required for IOP and visual field testing."
    elif prob <= 0.35:
        verdict    = "Normal"
        confidence = "High"
        action     = "No signs of glaucoma detected. Routine follow-up in 12 months recommended."
    else:
        verdict    = "Borderline — refer for review"
        confidence = "Low"
        action     = "Borderline result. Refer for IOP measurement and visual field test to confirm."

    return {
        "probability":      round(prob, 4),
        "stability":        round(std,  4),
        "verdict":          verdict,
        "confidence":       confidence,
        "action":           action,
        "preprocessed_b64": preprocessed_b64,
        "gradcam_url":      gradcam_b64,
        "threshold":        OPTIMAL_THRESHOLD,
        "model_auc":        0.9731,
    }