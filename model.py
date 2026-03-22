import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from huggingface_hub import hf_hub_download

# ── Config ──
IMG_SIZE   = 256
DEVICE     = torch.device('cpu')
HF_REPO    = 'Salonideshmukh/glaucoma-detection-model'
MODEL_FILE = 'best_glaucoma_model.pth'

# ── Model ──
class GlaucomaClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b2', pretrained=False, num_classes=0, global_pool=''
        )
        feat_dim = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
        self.gradients  = None
        self.activations = None

    def save_gradient(self, grad):
        self.gradients = grad

    def forward(self, x):
        feats = self.backbone(x)
        if feats.requires_grad:
            feats.register_hook(self.save_gradient)
        self.activations = feats
        return self.head(self.pool(feats))


def load_model():
    model_path = hf_hub_download(repo_id=HF_REPO, filename=MODEL_FILE)
    model      = GlaucomaClassifier(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model


# ── Preprocessing ──
def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def ben_graham_normalization(img, sigmaX=10):
    return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)

def preprocess_image(img_array, size=IMG_SIZE):
    """
    Input  : numpy RGB array from Streamlit
    Output : preprocessed numpy RGB array
    Center crops to focus on optic disc region.
    """
    img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    half   = min(w, h) // 2
    img    = img[max(0,cy-half):min(h,cy+half),
                 max(0,cx-half):min(w,cx+half)]
    img = cv2.resize(img, (size, size))
    img = apply_clahe(img)
    img = ben_graham_normalization(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def to_tensor(img_rgb):
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = img_rgb.astype(np.float32) / 255.0
    img  = (img - mean) / std
    img  = torch.from_numpy(img).permute(2, 0, 1).float()
    return img


def predict(model, img_array, threshold=0.35):
    """
    Full inference pipeline.
    img_array : numpy RGB array from Streamlit
    Returns   : preprocessed image, grad-cam, prediction, probability
    """
    img_rgb    = preprocess_image(img_array)
    img_tensor = to_tensor(img_rgb)

    model.eval()
    inp = img_tensor.unsqueeze(0).to(DEVICE)

    features = model.backbone(inp)
    features.retain_grad()
    pooled   = model.pool(features)
    output   = model.head(pooled)

    pred_class = output.argmax(dim=1).item()
    prob       = F.softmax(output, dim=1)[0, 1].item()

    model.zero_grad()
    output[0, pred_class].backward()

    grads   = features.grad
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam     = F.relu((weights * features).sum(dim=1, keepdim=True))
    cam     = F.interpolate(cam, (IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
    cam     = cam.squeeze().detach().numpy()
    cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    prediction = 'Glaucoma' if prob >= threshold else 'Normal'
    return img_rgb, cam, prediction, prob