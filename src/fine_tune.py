import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import albumentations as A
import supervision as sv
from segment_anything import sam_model_registry
from roboflow import Roboflow

# =====================================================================
# CONFIGURACIÓN CENTRAL
# =====================================================================
CONFIG = {
    # --- Dataset ---
    "roboflow_api_key":   "G4Du5mo95CyRnbcA1NCC",
    "roboflow_workspace": "jesus-armando-rosas",
    "roboflow_project":   "futcopa",
    "roboflow_version":   2,
    "roboflow_format":    "coco-segmentation",

    # --- Modelo SAM ---
    "sam_model":          "vit_b",
    "sam_checkpoint":     "sam_vit_b_01ec64.pth",
    "output_checkpoint":  "sam_finetuned.pth",

    # --- Entrenamiento ---
    "epochs":             10,
    "batch_size":         2,
    "learning_rate":      1e-4,
    "weight_decay":       1e-4,
    "drop_last":          True,

    # --- Estrategia de prompts (NUEVO) ---
    # "bbox_only"     → solo bounding box (comportamiento original)
    # "mask_only"     → solo máscara GT como prompt (más fiel a las anotaciones)
    # "bbox_and_mask" → ambos (más información al modelo, recomendado)
    # "iterative"     → bbox en iter 1, luego la máscara predicha como prompt en iter 2
    "prompt_strategy":    "bbox_and_mask",

    # Número de iteraciones de refinamiento (solo para "iterative")
    "refine_iters":       2,

    # Tamaño al que SAM espera las máscaras de prompt (NO cambiar)
    "sam_prompt_mask_size": 256,

    # --- Augmentaciones ---
    "aug_horizontal_flip":      True,
    "aug_flip_prob":            0.5,
    "aug_brightness_contrast":  True,
    "aug_brightness_prob":      0.3,
    "aug_color_jitter":         True,
    "aug_color_jitter_prob":    0.2,
    "aug_rotate":               False,
    "aug_rotate_prob":          0.3,
    "aug_scale":                False,
    "aug_scale_prob":           0.3,

    # --- Loss ---
    # "dice_bce"   → DiceLoss + BCELoss
    # "focal_dice" → Focal + Dice (pocas máscaras positivas)
    # "dice_bce_iou" → DiceLoss + BCE + supervisión del score IoU de SAM (recomendado)
    "loss_function":      "dice_bce_iou",

    # Peso del término de IoU en la loss
    "iou_loss_weight":    1.0,

    # --- Scheduler ---
    "scheduler":          "cosine",
    "lr_min":             1e-6,
    "step_size":          3,
    "step_gamma":         0.5,

    # --- Control ---
    "log_interval":       5,
    "save_best":          True,
    "early_stopping":     True,
    "patience":           3,
}

SAM_IMAGE_SIZE = 1024   # SAM siempre trabaja a 1024×1024


# =====================================================================
# 1. INSTALACIÓN DE DEPENDENCIAS
# =====================================================================
def install_dependencies():
    print("Instalando librerías...")
    os.system("pip install -q git+https://github.com/facebookresearch/segment-anything.git")
    os.system("pip install -q albumentations opencv-python-headless roboflow supervision")
    os.system(f"wget -q https://dl.fbaipublicfiles.com/segment_anything/{CONFIG['sam_checkpoint']}")
    print("✓ Dependencias listas.\n")


# =====================================================================
# 2. AUGMENTACIONES
# =====================================================================
def build_transforms():
    transforms = []
    if CONFIG["aug_horizontal_flip"]:
        transforms.append(A.HorizontalFlip(p=CONFIG["aug_flip_prob"]))
    if CONFIG["aug_brightness_contrast"]:
        transforms.append(A.RandomBrightnessContrast(p=CONFIG["aug_brightness_prob"]))
    if CONFIG["aug_color_jitter"]:
        transforms.append(A.ColorJitter(p=CONFIG["aug_color_jitter_prob"]))
    if CONFIG["aug_rotate"]:
        transforms.append(A.Rotate(limit=15, p=CONFIG["aug_rotate_prob"]))
    if CONFIG["aug_scale"]:
        transforms.append(A.RandomScale(scale_limit=0.2, p=CONFIG["aug_scale_prob"]))

    if transforms:
            print(f"✓ Augmentaciones activas: {[type(t).name for t in transforms]}")
    else:
            print("✓ Sin augmentaciones")
    return A.Compose(transforms, additional_targets={"mask": "mask"}) if transforms else None


# =====================================================================
# 3. DATASET — una muestra por INSTANCIA, no por imagen
# =====================================================================
def get_bounding_box(mask: np.ndarray) -> list[int]:
    """Bounding box apretado alrededor de la máscara."""
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0:
        return [0, 0, SAM_IMAGE_SIZE, SAM_IMAGE_SIZE]
    x_min, x_max = int(np.min(x_indices)), int(np.max(x_indices))
    y_min, y_max = int(np.min(y_indices)), int(np.max(y_indices))
    # Pequeño padding para estabilidad
    pad = 5
    h, w = mask.shape
    return [
        max(0, x_min - pad),
        max(0, y_min - pad),
        min(w - 1, x_max + pad),
        min(h - 1, y_max + pad),
    ]


class SAMInstanceDataset(Dataset):
    """
    Cada elemento del dataset es UNA instancia (máscara individual),
    no una imagen completa.  Esto permite usar la máscara GT como
    prompt directamente, que es lo que buscamos.
    """

    def init(self, data_dir: str, json_path: str, transform=None):
        dataset = sv.DetectionDataset.from_coco(
            images_directory_path=data_dir,
            annotations_path=json_path,
        )

        self.items: list[dict] = []
        self.transform = transform

        for _, image, detections in dataset:
            if detections.mask is None or len(detections.mask) == 0:
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for inst_mask in detections.mask:          # shape: (H, W) bool
                inst_mask = inst_mask.astype(np.uint8)
                if inst_mask.sum() == 0:
                    continue
                self.items.append({
                    "image": image_rgb,
                    "mask":  inst_mask,
                })

        print(f"✓ Dataset: {len(self.items)} instancias desde {data_dir}")

    def len(self) -> int:
        return len(self.items)

    def getitem(self, idx: int):
        item  = self.items[idx]
        image = item["image"].copy()
        mask  = item["mask"].copy()

        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask  = aug["mask"]

        # Redimensionar a SAM_IMAGE_SIZE
        image = cv2.resize(image, (SAM_IMAGE_SIZE, SAM_IMAGE_SIZE),
                           interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  (SAM_IMAGE_SIZE, SAM_IMAGE_SIZE),
                           interpolation=cv2.INTER_NEAREST)

        bbox = get_bounding_box(mask)

        # Máscara de prompt: SAM espera (1, H_prompt, W_prompt) ∈ ℝ
        # Se pasa en espacio logit: positivo = foreground, negativo = background
        prompt_size = CONFIG["sam_prompt_mask_size"]
        mask_small  = cv2.resize(mask, (prompt_size, prompt_size),
                                 interpolation=cv2.INTER_NEAREST).astype(np.float32)
        # Convertir a logits: 1 → +10, 0 → -10  (SAM usa threshold en 0)
        mask_logits = mask_small * 20.0 - 10.0          # rango [-10, +10]

        return (
            torch.tensor(image,       dtype=torch.float32).permute(2, 0, 1),  # (3, H, W)
            torch.tensor(mask,        dtype=torch.float32).unsqueeze(0),       # (1, H, W)
            torch.tensor(bbox,        dtype=torch.float32),                    # (4,)
            torch.tensor(mask_logits, dtype=torch.float32).unsqueeze(0),       # (1, P, P)
        )


# =====================================================================
# 4. FUNCIONES DE PÉRDIDA
# =====================================================================
class DiceBCELoss(nn.Module):
    def forward(self, pred_logits, target):
        pred = torch.sigmoid(pred_logits).view(-1)
        tgt  = target.view(-1)
        bce  = F.binary_cross_entropy(pred, tgt)
        dice = 1 - (2 * (pred * tgt).sum() + 1e-5) / (pred.sum() + tgt.sum() + 1e-5)
        return bce + dice


class FocalDiceLoss(nn.Module):
    def init(self, alpha=0.8, gamma=2.0):
        super().init()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits, target):
        pred = torch.sigmoid(pred_logits).view(-1)
        tgt  = target.view(-1)
        bce  = F.binary_cross_entropy(pred, tgt, reduction="none")
        pt   = torch.where(tgt == 1, pred, 1 - pred)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        dice  = 1 - (2 * (pred * tgt).sum() + 1e-5) / (pred.sum() + tgt.sum() + 1e-5)
        return focal.mean() + dice


class DiceBCEIoULoss(nn.Module):
    """
    DiceBCE sobre la máscara predicha + MSE sobre el score de IoU que
    predice el mask_decoder de SAM.  Supervisar el IoU score ayuda a
    que SAM aprenda a seleccionar la mejor máscara automáticamente.
    """
    def init(self, iou_weight: float = 1.0):
        super().init()
        self.iou_weight = iou_weight

    def mask_loss(self, pred_logits, target):
        pred = torch.sigmoid(pred_logits).view(-1)
        tgt  = target.view(-1)
        bce  = F.binary_cross_entropy(pred, tgt)
        dice = 1 - (2 * (pred * tgt).sum() + 1e-5) / (pred.sum() + tgt.sum() + 1e-5)
        return bce + dice

    def iou_loss(self, pred_logits, target, iou_pred):
        """MSE entre el IoU real (calculado con la máscara binarizada) y el predicho."""
        with torch.no_grad():
            pred_bin = (torch.sigmoid(pred_logits) > 0.5).float().view(-1)
            tgt_bin  = target.view(-1)
            inter    = (pred_bin * tgt_bin).sum()
            union    = pred_bin.sum() + tgt_bin.sum() - inter
            iou_real = (inter + 1e-5) / (union + 1e-5)
        return F.mse_loss(iou_pred.squeeze(), iou_real)

    def forward(self, pred_logits, target, iou_pred=None):
        loss = self.mask_loss(pred_logits, target)
        if iou_pred is not None:
            loss = loss + self.iou_weight * self.iou_loss(pred_logits, target, iou_pred)
        return loss


def build_criterion():
    options = {
        "dice_bce":     DiceBCELoss,
        "focal_dice":   FocalDiceLoss,
        "dice_bce_iou": lambda: DiceBCEIoULoss(iou_weight=CONFIG["iou_loss_weight"]),
    }
    key = CONFIG["loss_function"]
    assert key in options, f"Loss '{key}' no reconocida. Opciones: {list(options)}"
    criterion = options[key]() if callable(options[key]) else options[key]()
    print(f"✓ Loss: {key}")
    return criterion


# =====================================================================
# 5. FORWARD PASS — estrategias de prompt
# =====================================================================
def forward_with_prompt(sam, img_emb, bbox, mask_prompt, strategy: str, device):
    """
    Ejecuta prompt_encoder + mask_decoder con la estrategia indicada.

    Retorna:
        mask_pred  : tensor (1, 1, H, W) en espacio logit
        iou_pred   : tensor (1, 1)  score de IoU predicho por SAM
    """
    bbox_th = bbox.unsqueeze(0).to(device)          # (1, 4)

    if strategy == "bbox_only":
        sparse, dense = sam.prompt_encoder(
            points=None, boxes=bbox_th, masks=None
        )

    elif strategy == "mask_only":
        sparse, dense = sam.prompt_encoder(
            points=None, boxes=None, masks=mask_prompt.unsqueeze(0).to(device)
        )

    elif strategy == "bbox_and_mask":
        sparse, dense = sam.prompt_encoder(
            points=None,
            boxes=bbox_th,
            masks=mask_prompt.unsqueeze(0).to(device),    # (1, 1, P, P)
        )
    elif strategy == "iterative":
        # Iteración 1: solo bbox
        sparse, dense = sam.prompt_encoder(
            points=None, boxes=bbox_th, masks=None
        )
        mask_pred, iou_pred = sam.mask_decoder(
            image_embeddings=img_emb.unsqueeze(0),
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        # Iteraciones de refinamiento: la predicción anterior como prompt
        for _ in range(CONFIG["refine_iters"] - 1):
            prev_mask = F.interpolate(
                mask_pred,
                size=(CONFIG["sam_prompt_mask_size"], CONFIG["sam_prompt_mask_size"]),
                mode="bilinear", align_corners=False,
            )
            sparse, dense = sam.prompt_encoder(
                points=None, boxes=bbox_th, masks=prev_mask.detach()
            )
            mask_pred, iou_pred = sam.mask_decoder(
                image_embeddings=img_emb.unsqueeze(0),
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
        return mask_pred, iou_pred

    else:
        raise ValueError(f"Estrategia desconocida: {strategy}")

    mask_pred, iou_pred = sam.mask_decoder(
        image_embeddings=img_emb.unsqueeze(0),
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return mask_pred, iou_pred       # (1, 1, 256, 256), (1, 1)


# =====================================================================
# 6. VERIFICACIÓN DE FINE-TUNING
# =====================================================================
def snapshot_weights(sam):
    return {k: v.clone() for k, v in sam.mask_decoder.state_dict().items()}


def verify_finetuning(sam, initial_weights):
    changed, total, max_delta = 0, 0, 0.0
    for k, v_now in sam.mask_decoder.state_dict().items():
        delta = (v_now - initial_weights[k]).abs()
        max_delta = max(max_delta, delta.max().item())
        if delta.sum().item() > 0:
            changed += 1
        total += 1
    pct = 100 * changed / total if total else 0
    print(f"\n{'='*55}")
    print(f"  VERIFICACIÓN DE FINE-TUNING")
    print(f"  Capas modificadas : {changed}/{total}  ({pct:.1f}%)")
    print(f"  Δ peso máximo     : {max_delta:.6f}")
    print("  ✅  Fine-tuning CONFIRMADO" if changed > 0 else "  ❌  Pesos sin cambio")
    print(f"{'='*55}\n")
    return changed > 0


def verify_frozen_layers(sam):
    print("\n--- Estado de gradientes por módulo ---")
    for name, module in [("image_encoder",  sam.image_encoder),
                          ("prompt_encoder", sam.prompt_encoder),
                          ("mask_decoder",   sam.mask_decoder)]:
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen    = sum(p.numel() for p in module.parameters() if not p.requires_grad)
        status    = "🔒 CONGELADO" if trainable == 0 else "🔥 ENTRENANDO"
        print(f"  {name:<18} {status}  (entrenables={trainable:,}  congelados={frozen:,})")
    print()


# =====================================================================
# 7. ENTRENAMIENTO
# =====================================================================
def train_sam(data_dir: str, json_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*55}")
    print("  CONFIGURACIÓN DE ENTRENAMIENTO")
    print(f"{'='*55}")
    for k, v in CONFIG.items():
        print(f"  {k:<30}: {v}")
    print(f"  {'device':<30}: {device}")
    print(f"{'='*55}\n")

    # --- Modelo ---
    sam = sam_model_registry[CONFIG["sam_model"]](
        checkpoint=CONFIG["sam_checkpoint"]
    ).to(device)
    for p in sam.image_encoder.parameters():  p.requires_grad = False
    for p in sam.prompt_encoder.parameters(): p.requires_grad = False
    verify_frozen_layers(sam)
    initial_weights = snapshot_weights(sam)

    # --- Dataset ---
    transform = build_transforms()
    dataset   = SAMInstanceDataset(data_dir, json_path, transform)
    loader    = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        drop_last=CONFIG["drop_last"],
    )
    print(f"✓ {len(loader)} batches por época  |  batch_size={CONFIG['batch_size']}\n")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        sam.mask_decoder.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )

    # --- Scheduler ---
    scheduler = None
    if CONFIG["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=CONFIG["lr_min"]
        )
        print(f"✓ Scheduler: CosineAnnealingLR  "
              f"(lr {CONFIG['learning_rate']} → {CONFIG['lr_min']})")
    elif CONFIG["scheduler"] == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=CONFIG["step_size"], gamma=CONFIG["step_gamma"]
        )
        print(f"✓ Scheduler: StepLR")
    else:
        print("✓ Scheduler: ninguno")

    # --- Loss ---
    criterion = build_criterion()
    use_iou_loss = isinstance(criterion, DiceBCEIoULoss)

    strategy = CONFIG["prompt_strategy"]
    print(f"✓ Estrategia de prompt: {strategy}\n")

    # --- Loop ---
    best_loss         = float("inf")
    epochs_no_improve = 0
    history           = []

    sam.train()
    print(f"\n{'='*55}")
    print("  INICIO DEL ENTRENAMIENTO")
    print(f"{'='*55}\n")

    for epoch in range(CONFIG["epochs"]):
        epoch_losses = []

        for batch_idx, (images, masks, bboxes, mask_prompts) in enumerate(
            tqdm(loader, desc=f"Época {epoch+1}/{CONFIG['epochs']}")
        ):
            images       = images.to(device)        # (B, 3, 1024, 1024)
            masks        = masks.to(device)          # (B, 1, 1024, 1024)
            bboxes       = bboxes.to(device)         # (B, 4)
            mask_prompts = mask_prompts.to(device)   # (B, 1, 256, 256)

            optimizer.zero_grad()

            # Image encoder: se corre sobre todo el batch de una vez
            with torch.no_grad():
                img_embs = sam.image_encoder(sam.preprocess(images))  # (B, C, H, W)

            batch_loss = torch.tensor(0.0, device=device)

            for i in range(images.shape[0]):
                mask_pred, iou_pred = forward_with_prompt(
                    sam,
                    img_embs[i],
                    bboxes[i],
                    mask_prompts[i],
                    strategy,
                    device,
                )

                # Upscale predicción a 1024×1024 para comparar con GT
                mask_pred_up = F.interpolate(
                    mask_pred,
                    size=(SAM_IMAGE_SIZE, SAM_IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )

                if use_iou_loss:
                    loss_i = criterion(mask_pred_up, masks[i].unsqueeze(0), iou_pred)
                else:
                    loss_i = criterion(mask_pred_up, masks[i].unsqueeze(0))

                batch_loss = batch_loss + loss_i

            avg_loss = batch_loss / images.shape[0]
            avg_loss.backward()
            optimizer.step()

            loss_val = avg_loss.item()
            epoch_losses.append(loss_val)

            if (batch_idx + 1) % CONFIG["log_interval"] == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                tqdm.write(
                    f"  [época {epoch+1}  batch {batch_idx+1}/{len(loader)}]"
                    f"  loss={loss_val:.4f}  lr={lr_now:.2e}"
                )
        mean_loss = float(np.mean(epoch_losses))
        history.append(mean_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\n  → Época {epoch+1:>2}  loss_media={mean_loss:.4f}")