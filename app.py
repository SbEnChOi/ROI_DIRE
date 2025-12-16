import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
from flask import Flask, render_template, request, jsonify
from utils.utils import get_network, str2bool
from dire_utils import DireComputer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables
resnet_model = None
dire_computer = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_models():
    global resnet_model, dire_computer
    
    # Paths
    # Using ImageNet classifier for general purpose detection (matching the diffusion model)
    resnet_path = "d:/BaiduNetdiskDownload/DiffusionForensics/checkpoints/imagenet_adm.pth"
    diffusion_path = "d:/BaiduNetdiskDownload/DiffusionForensics/checkpoints/256x256_diffusion_uncond.pt"
    
    print("="*40)
    print(f" DEVICE STATUS: {device.upper()}")
    if device == 'cuda':
        print(f" GPU: {torch.cuda.get_device_name(0)}")
    print("="*40)
    
    # 1. Load ResNet (Classifier)
    try:
        print(f"Loading ResNet from {resnet_path}...")
        resnet_model = get_network("resnet50")
        state_dict = torch.load(resnet_path, map_location="cpu")
        if "model" in state_dict:
            state_dict = state_dict["model"]
        resnet_model.load_state_dict(state_dict)
        resnet_model.eval()
        resnet_model.to(device)
        print("ResNet loaded successfully!")
    except Exception as e:
        print(f"Error loading ResNet: {e}")
    
    # 2. Load Diffusion (DIRE Computer)
    try:
        if os.path.exists(diffusion_path):
            print(f"Loading Diffusion Model from {diffusion_path}...")
            # Note: DireComputer handles its own loading and device internally
            dire_computer = DireComputer(diffusion_path, device, use_fp16=False)
            print("Diffusion Model loaded successfully!")
        else:
            print(f"Warning: Diffusion model not found at {diffusion_path}")
            print("Please run download_model.py first.")
    except Exception as e:
        print(f"Error loading Diffusion Model: {e}")

# Load models on startup
load_models()

# Preprocessing for ResNet
resnet_trans = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

# Preprocessing for DIRE (Must be 256x256)
# IMPORTANT: Use BICUBIC to preserve high-freq details (Real artifacts)
# Bilinear smoothing makes real images look like AI (easy to reconstruct)
dire_trans = transforms.Compose([
    transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            if resnet_model is None:
                return jsonify({'error': 'ResNet model not loaded'}), 500

            # 1. Load Image
            img = Image.open(filepath).convert("RGB")
            
            # 2. Compute DIRE (if available)
            if dire_computer:
                # Resize and Crop to 256x256 for DIRE
                dire_input_tensor = dire_trans(img)
                
                print("Computing DIRE... (this may take a while on CPU)")
                # dire_computer now returns dire and recons for debugging
                dire_img_tensor, recons_tensor = dire_computer.compute_dire(dire_input_tensor, debug=True)
                
                # Convert back to PIL
                dire_img_pil = transforms.ToPILImage()(dire_img_tensor)
                recons_img_pil = transforms.ToPILImage()(recons_tensor)
                
                # Save debug images
                base_name = os.path.splitext(file.filename)[0]
                dire_img_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], f"{base_name}_dire.png"))
                recons_img_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], f"{base_name}_recons.png"))
                
                # Use DIRE image for classification
                target_img = dire_img_pil
                step_info = "DIRE Computed (Formatted to 256x256)"
                
                # Calculate DIRE score (Mean Pixel Intensity)
                dire_mean = dire_img_tensor.mean().item() * 255.0
            else:
                # Fallback to raw image if diffusion model missing
                target_img = img
                step_info = "Raw Image (DIRE Skipped)"
                dire_mean = -1

            # 3. Classify
            # ResNet expects specific normalization
            img_t = resnet_trans(target_img) 
            img_t = TF.normalize(img_t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            in_tens = img_t.unsqueeze(0).to(device)
            
            print(f"[DEBUG] ResNet Model Device: {next(resnet_model.parameters()).device}")
            print(f"[DEBUG] ResNet Input Device: {in_tens.device}")
            print(f"[DEBUG] ResNet Input Stats: min={in_tens.min().item():.4f}, max={in_tens.max().item():.4f}, mean={in_tens.mean().item():.4f}")
            
            with torch.no_grad():
                logits = resnet_model(in_tens)
                prob = logits.sigmoid().item()
                print(f"[DEBUG] Raw Logits: {logits.item():.4f}, Probability: {prob:.4f}")
            
            result = {
                'filename': file.filename,
                'probability': prob,
                'is_synthetic': prob > 0.5,
                'device': device,
                'pipeline': step_info,
                'dire_score': f"{dire_mean:.2f}"
            }
            return jsonify(result)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
