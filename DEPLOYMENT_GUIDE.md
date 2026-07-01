# Vercel Deployment Guide - Synthetic Image Detection

## Step 1: Extract Model Weights from Notebook

1. **Save your trained model from the Jupyter notebook:**

```python
# Add this to your notebook at the end of training
torch.save(model.state_dict(), 'model_weights.pth')
```

2. **Download the model file** from your Colab/local storage

## Step 2: Upload Model to Cloud Storage

Since Vercel has file size limits, host your model on:

### Option A: GitHub LFS (Recommended)
```bash
git lfs install
git lfs track "*.pth"
git add model_weights.pth
git commit -m "Add trained model"
git push
```

### Option B: Hugging Face Model Hub
```python
from huggingface_hub import upload_file
upload_file(
    path_or_fileobj="model_weights.pth",
    path_in_repo="model_weights.pth",
    repo_id="your-username/synthetic-detector"
)
```

### Option C: AWS S3 / Google Cloud Storage
Upload the .pth file and get a download link

## Step 3: Update api/predict.py

Add model download logic in `load_model()` function:

```python
import urllib.request
import os

MODEL_URL = "https://your-storage-url/model_weights.pth"
MODEL_PATH = "/tmp/model_weights.pth"

def load_model():
    global model
    if model is None:
        # Download model if not exists
        if not os.path.exists(MODEL_PATH):
            print("Downloading model...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        
        model = HybridModel()
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
        model.to(device)
        model.eval()
    return model
```

## Step 4: Deploy to Vercel

### 4.1 Install Vercel CLI
```bash
npm install -g vercel
```

### 4.2 Login to Vercel
```bash
vercel login
```

### 4.3 Deploy
```bash
vercel --prod
```

Or deploy via GitHub:
1. Push code to GitHub
2. Go to [vercel.com](https://vercel.com)
3. Click "Add New" → "Project"
4. Import your GitHub repository
5. Vercel auto-detects Python
6. Click "Deploy"

## Step 5: Test Your API

### Using cURL:
```bash
curl -X POST https://your-deployment.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "base64_encoded_image_here"}'
```

### Using Python:
```python
import requests
import base64

with open('test_image.jpg', 'rb') as f:
    image_base64 = base64.b64encode(f.read()).decode()

response = requests.post(
    'https://your-deployment.vercel.app/api/predict',
    json={'image': image_base64}
)

print(response.json())
```

## Step 6: Access the Web Interface

Visit: `https://your-deployment.vercel.app/`

## Troubleshooting

### Issue: Model file too large
- Use model quantization to reduce size
- Host model on separate storage (S3, Hugging Face, etc.)
- Use ONNX format (smaller and faster)

### Issue: Cold start timeout
- Optimize imports (lazy load)
- Use smaller models
- Consider upgrading to Vercel Pro

### Issue: Memory limit exceeded
- Reduce model size
- Enable streaming for large files
- Use CPU-optimized model

## Performance Optimization

1. **Use ONNX Runtime** (faster inference):
```bash
pip install onnxruntime
```

2. **Enable model caching** in Vercel:
```json
{
  "env": {
    "MODEL_CACHE": "/tmp/model_cache"
  }
}
```

3. **Add CDN caching** for static files

## Next Steps

1. ✅ Extract model weights
2. ✅ Upload model to cloud storage
3. ✅ Update MODEL_URL in api/predict.py
4. ✅ Deploy to Vercel
5. ✅ Test the API
6. ✅ Share your deployment link!

## Environment Variables (Optional)

Add to Vercel dashboard → Settings → Environment Variables:
- `MODEL_URL`: URL to your model file
- `MAX_IMAGE_SIZE`: Max image size in MB (default: 10)
