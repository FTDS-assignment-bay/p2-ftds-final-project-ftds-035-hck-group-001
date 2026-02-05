# ===============================
# 1. IMPORT LIBRARY
# ===============================
import streamlit as st
import torch
import torch.nn as nn
import timm
import csv
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent



# ===============================
# 2. DEVICE
# ===============================
device = "cuda" if torch.cuda.is_available() else "cpu"


# ===============================
# 3. MODEL DEFINITION
# ===============================
class DinoV2Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2",
            pretrained=False,
            num_classes=0
        )

        self.classifier = nn.Sequential(
            nn.Linear(384, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


# ===============================
# 4. LOAD MODEL (CACHE)
# ===============================
@st.cache_resource
def load_model():
    checkpoint_path = BASE_DIR / "checkpoints" / "balibirdid.pth"
    
    # Debug: show the path being used
    if not checkpoint_path.exists():
        st.error(f"⚠️ Model checkpoint not found at: {checkpoint_path}")
        st.info(f"BASE_DIR is: {BASE_DIR}")
        st.info(f"Files in BASE_DIR: {list(BASE_DIR.iterdir()) if BASE_DIR.exists() else 'BASE_DIR does not exist'}")
        checkpoints_dir = BASE_DIR / "checkpoints"
        if checkpoints_dir.exists():
            st.info(f"Files in checkpoints/: {list(checkpoints_dir.iterdir())}")
        return None, None

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False  # Add this to avoid warnings with newer PyTorch
        )

        class_names = checkpoint["class_names"]
        model = DinoV2Classifier(len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model.to(device)
        model.eval()

        return model, class_names
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None, None

# ===============================
# 5. LOAD METADATA CSV
# ===============================
@st.cache_data
def load_species_info():
    info = {}
    csv_path = BASE_DIR / "species_metadata.csv"
    
    if not csv_path.exists():
        st.warning(f"⚠️ Species metadata file not found at: {csv_path}")
        return info

    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                info[row["Spesies"]] = {
                    "nama_umum": row["Nama Umum"],
                    "nama_lokal": row["Nama Lokal"],
                    "status": row["Status"]
                }
    except Exception as e:
        st.warning(f"Error loading species metadata: {str(e)}")
    
    return info


# ===============================
# 6. IMAGE TRANSFORM
# ===============================
transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ===============================
# 7. RUN FUNCTION (FOR MULTI-PAGE APP)
# ===============================
def run():
    """Main function to run the prediction page"""
    
    st.title("🦜 Bali Bird Identifier (DINOv2)")
    st.caption("Upload image untuk identifikasi burung")

    # Load model and metadata
    model, class_names = load_model()
    
    # If model failed to load, stop here
    if model is None or class_names is None:
        st.stop()
    
    species_info = load_species_info()

    image = None

    uploaded_file = st.file_uploader(
        "Upload bird image (JPEG / PNG, max 10MB)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False
    )
    
    if uploaded_file is not None:
        if uploaded_file.size > 10 * 1024 * 1024:
            st.error("Image too large. Max size is 10MB.")
            st.stop()
    
        if uploaded_file.type not in ["image/jpeg", "image/png"]:
            st.error("Invalid file type. Use JPEG or PNG.")
            st.stop()
    
        from io import BytesIO
        try:
            image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
        except Exception:
            st.error("Failed to read image. Try a different file.")
            st.stop()

    if image is not None:
        # Display uploaded image
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        x = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)

        conf, pred = torch.max(probs, dim=1)

        predicted_species = class_names[pred.item()]
        normalized_species = predicted_species.replace("_", " ").strip()
        info = species_info.get(normalized_species, {})

        st.subheader("📌 Prediction Result")
        st.markdown(f"""
        **Nama Ilmiah:** {normalized_species}  
        **Nama Umum:** {info.get("nama_umum", "Unknown")}  
        **Nama Lokal:** {info.get("nama_lokal", "Unknown")}  
        **Status Konservasi:** {info.get("status", "Unknown")}  
        **Confidence:** {conf.item() * 100:.2f}%
        """)

        st.subheader("🔎 Top-5 Predictions")
        top5_conf, top5_idx = torch.topk(probs, 5)

        for i in range(5):
            species = class_names[top5_idx[0][i]]
            st.write(
                f"{i+1}. {species.replace('_', ' ')} "
                f"({top5_conf[0][i].item() * 100:.2f}%)"
            )


# ===============================
# 8. ENTRY POINT (if run directly)
# ===============================
if __name__ == "__main__":
    run()