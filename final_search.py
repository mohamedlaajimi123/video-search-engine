import os
import torch
import faiss
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

print("\n!!! RUNNING UNIVERSAL FIX VERSION !!!")
print("Loading AI Brain...")

# 1. SETUP
model_id = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_id)
processor = CLIPProcessor.from_pretrained(model_id)

# --- THE NEW "CAN OPENER" FUNCTION ---
def unpack_tensor(outputs):
    """
    If the AI gives us a Box (ModelOutput), open it to find the Tensor.
    If it gives us a Tensor, just use it.
    """
    # Case 1: It's already a Tensor (Good!)
    if hasattr(outputs, 'detach'):
        return outputs.detach().numpy().flatten()
    
    # Case 2: It's a Box. Let's look inside.
    # We check common names for where the vector hides.
    if hasattr(outputs, 'image_embeds'):
        return outputs.image_embeds.detach().numpy().flatten()
    elif hasattr(outputs, 'text_embeds'):
        return outputs.text_embeds.detach().numpy().flatten()
    elif hasattr(outputs, 'pooler_output'):
        return outputs.pooler_output.detach().numpy().flatten()
    elif hasattr(outputs, 'last_hidden_state'):
        # Fallback: take the first token of the last layer
        return outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    
    # Case 3: We have no idea what this is.
    print(f"DEBUG: Unknown object type: {type(outputs)}")
    print(f"DEBUG: Available keys: {outputs.__dict__.keys()}")
    raise ValueError("Could not find vector in AI output.")

# Helper: Force Image to Numbers
def get_image_embedding(image_path):
    image = Image.open(image_path)
    inputs = processor(images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    # Use the can opener
    return unpack_tensor(outputs)

# Helper: Force Text to Numbers
def get_text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.get_text_features(**inputs)
    # Use the can opener
    return unpack_tensor(outputs)

# 2. INDEXING
image_folder = "frames"
if not os.path.exists(image_folder):
    print("ERROR: I can't find the 'frames' folder.")
    exit()

image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png'))]
image_files.sort()

if not image_files:
    print("Error: The 'frames' folder is empty!")
    exit()

print(f"Found {len(image_files)} images. Reading them now...")

vectors = []
valid_files = []

for i, filename in enumerate(image_files):
    try:
        path = os.path.join(image_folder, filename)
        vec = get_image_embedding(path)
        vectors.append(vec)
        valid_files.append(filename)
        if i % 5 == 0:
            print(f"Processed {i}/{len(image_files)}...", end="\r")
    except Exception as e:
        print(f"\nSkipping {filename}: {e}")

# Build Database
if vectors:
    d = vectors[0].shape[0] 
    index = faiss.IndexFlatL2(d) 
    matrix = np.array(vectors).astype('float32')
    faiss.normalize_L2(matrix) 
    index.add(matrix)
    print(f"\nDone! Indexed {index.ntotal} images.")
else:
    print("Failed to index anything.")
    exit()

# 3. SEARCH LOOP
while True:
    query = input("\nSearch your video (or 'q' to quit): ")
    if query.lower() == 'q':
        break

    try:
        text_vec = get_text_embedding(query)
        text_vec = np.array([text_vec]).astype('float32')
        faiss.normalize_L2(text_vec)
        
        k = 3
        distances, indices = index.search(text_vec, k)

        print(f"\nTop matches for '{query}':")
        for i in range(k):
            idx = indices[0][i]
            fname = valid_files[idx]
            print(f"  {i+1}. {fname}")
            
            if i == 0:
                full_path = os.path.join(image_folder, fname)
                try:
                    os.startfile(full_path)
                except:
                    pass
    except Exception as e:
        print(f"Search Error: {e}")