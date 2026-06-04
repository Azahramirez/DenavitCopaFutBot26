import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import supervision as sv
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# =====================================================================
# CONFIGURACIÓN DE TEST (Ajusta según tu setup)
# =====================================================================
CONFIG = {
    "sam_model": "vit_b",               # Elige tu tipo de backbone (vit_h, vit_l, vit_b)
    "sam_checkpoint": "./models/sam_finetuned_best.pth",  # Tu archivo .pth entrenado
    "sam_prompt_mask_size": 256,
    "prompt_strategy": "bbox_only",     # Opciones: bbox_only, mask_only, bbox_and_mask, iterative
    "refine_iters": 3,
    "batch_size": 1,                    # Mantener en 1 para evaluación y guardado visual estable
}
SAM_IMAGE_SIZE = 1024
OUTPUT_VIS_DIR = "./test_results"
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)


# =====================================================================
# DATASET Y AUXILIARES (Sin augmentaciones para Test)
# =====================================================================
def get_bounding_box(mask: np.ndarray) -> list[int]:
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0:
        return [0, 0, SAM_IMAGE_SIZE, SAM_IMAGE_SIZE]
    x_min, x_max = int(np.min(x_indices)), int(np.max(x_indices))
    y_min, y_max = int(np.min(y_indices)), int(np.max(y_indices))
    pad = 5
    h, w = mask.shape
    return [max(0, x_min - pad), max(0, y_min - pad), min(w - 1, x_max + pad), min(h - 1, y_max + pad)]


class SAMInstanceDatasetTest(Dataset):
    def __init__(self, data_dir: str, json_path: str):
        dataset = sv.DetectionDataset.from_coco(
            images_directory_path=data_dir,
            annotations_path=json_path,
        )
        self.items = []
        for _, image, detections in dataset:
            if detections.mask is None or len(detections.mask) == 0:
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for inst_mask in detections.mask:
                inst_mask = inst_mask.astype(np.uint8)
                if inst_mask.sum() == 0:
                    continue
                self.items.append({
                    "image": image_rgb,
                    "mask":  inst_mask,
                })
        print(f"✓ Dataset de Test: {len(self.items)} instancias cargadas.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item  = self.items[idx]
        image = item["image"].copy()
        mask  = item["mask"].copy()

        # Resize a tamaño estándar SAM
        image_resized = cv2.resize(image, (SAM_IMAGE_SIZE, SAM_IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        mask_resized  = cv2.resize(mask,  (SAM_IMAGE_SIZE, SAM_IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

        bbox = get_bounding_box(mask_resized)
        prompt_size = CONFIG["sam_prompt_mask_size"]
        mask_small  = cv2.resize(mask_resized, (prompt_size, prompt_size), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        mask_logits = mask_small * 20.0 - 10.0

        return (
            torch.tensor(image_resized, dtype=torch.float32).permute(2, 0, 1),
            torch.tensor(mask_resized,  dtype=torch.float32).unsqueeze(0),
            torch.tensor(bbox,        dtype=torch.float32),
            torch.tensor(mask_logits, dtype=torch.float32).unsqueeze(0),
            image # Retornamos la imagen original escalada para visualización posterior
        )

# =====================================================================
# STRATEGY FORWARD (Copiado de tu script original)
# =====================================================================
def forward_with_prompt(sam, img_emb, bbox, mask_prompt, strategy: str, device):
    bbox_th = bbox.unsqueeze(0).to(device)
    if strategy == "bbox_only":
        sparse, dense = sam.prompt_encoder(points=None, boxes=bbox_th, masks=None)
    elif strategy == "mask_only":
        sparse, dense = sam.prompt_encoder(points=None, boxes=None, masks=mask_prompt.unsqueeze(0).to(device))
    elif strategy == "bbox_and_mask":
        sparse, dense = sam.prompt_encoder(points=None, boxes=bbox_th, masks=mask_prompt.unsqueeze(0).to(device))
    elif strategy == "iterative":
        sparse, dense = sam.prompt_encoder(points=None, boxes=bbox_th, masks=None)
        mask_pred, iou_pred = sam.mask_decoder(
            image_embeddings=img_emb.unsqueeze(0),
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        for _ in range(CONFIG["refine_iters"] - 1):
            prev_mask = F.interpolate(
                mask_pred,
                size=(CONFIG["sam_prompt_mask_size"], CONFIG["sam_prompt_mask_size"]),
                mode="bilinear", align_corners=False,
            )
            sparse, dense = sam.prompt_encoder(points=None, boxes=bbox_th, masks=prev_mask.detach())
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
    return mask_pred, iou_pred

# =====================================================================
# LOOP DE EVALUACIÓN / TEST
# =====================================================================
def test_sam(data_dir: str, json_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Evaluando en dispositivo: {device}")

    # Cargar el modelo e importar pesos guardados
    from segment_anything import sam_model_registry
    sam = sam_model_registry[CONFIG["sam_model"]](checkpoint=CONFIG["sam_checkpoint"]).to(device)
    
    # Forzar modo evaluación
    sam.eval()

    dataset = SAMInstanceDatasetTest(data_dir, json_path)
    loader  = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    strategy = CONFIG["prompt_strategy"]
    ious = []

    print(f"\n🚀 Iniciando Test Visual e IoU cuantitativo...")
    
    # Desactivar cálculo de gradientes por completo
    with torch.no_grad():
        for idx, (images, masks, bboxes, mask_prompts, orig_imgs) in enumerate(tqdm(loader, desc="Testing")):
            images       = images.to(device)
            masks        = masks.to(device)
            bboxes       = bboxes.to(device)
            mask_prompts = mask_prompts.to(device)

            # Extraer embeddings de imagen
            img_embs = sam.image_encoder(sam.preprocess(images))

            for i in range(images.shape[0]):
                mask_pred, _ = forward_with_prompt(
                    sam, img_embs[i], bboxes[i], mask_prompts[i], strategy, device
                )

                mask_pred_up = F.interpolate(
                    mask_pred, size=(SAM_IMAGE_SIZE, SAM_IMAGE_SIZE), mode="bilinear", align_corners=False
                )

                # Binarizar la máscara predicha y la real
                pred_bin = (torch.sigmoid(mask_pred_up) > 0.5).float().squeeze()
                tgt_bin  = masks[i].squeeze()

                # Calcular IoU real de esta instancia
                inter = (pred_bin * tgt_bin).sum().item()
                union = pred_bin.sum().item() + tgt_bin.sum().item() - inter
                iou = (inter + 1e-5) / (union + 1e-5)
                ious.append(iou)

                # --- GUARDAR COMPROBACIÓN VISUAL (Primeras 20 muestras) ---
                if idx < 20:
                    img_np = orig_imgs[i].numpy().astype(np.uint8)
                    pred_mask_np = pred_bin.cpu().numpy().astype(np.uint8)
                    gt_mask_np = tgt_bin.cpu().numpy().astype(np.uint8)

                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    # Original con la Bounding Box de entrada como referencia
                    axes[0].imshow(img_np)
                    box = bboxes[i].cpu().numpy()
                    axes[0].rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1], 
                                                 fill=False, color='red', linewidth=2)
                    axes[0].add_patch(axes[0].rect)
                    axes[0].set_title("Input Img + Prompt Box")
                    axes[0].axis('off')

                    # Ground Truth (Roboflow)
                    axes[1].imshow(img_np)
                    axes[1].imshow(gt_mask_np, alpha=0.5, cmap='jet')
                    axes[1].set_title("Ground Truth (Roboflow)")
                    axes[1].axis('off')

                    # Predicción de tu SAM modificado
                    axes[2].imshow(img_np)
                    axes[2].imshow(pred_mask_np, alpha=0.5, cmap='prism')
                    axes[2].set_title(f"SAM Pred (IoU: {iou:.3f})")
                    axes[2].axis('off')

                    plt.tight_layout()
                    plt.savefig(f"{OUTPUT_VIS_DIR}/sample_{idx}_{i}.png", bbox_inches='tight')
                    plt.close()

    # Mostrar métricas globales de test
    mean_iou = np.mean(ious)
    print(f"\n{'='*55}")
    print(f"  RESULTADOS GLOBALES DE EVALUACIÓN")
    print(f"  Muestras totales evaluadas: {len(ious)}")
    print(f"  Mean IoU (Jaccard Index)  : {mean_iou:.4f} ({mean_iou*100:.1f}%)")
    print(f"  Gráficos guardados en     : {OUTPUT_VIS_DIR}")
    print(f"{'='*55}\n")

# Para ejecutarlo llama a la función apuntando a tus carpetas de prueba locales:
test_sam("data/valid", "data/valid/_annotations.coco.json")