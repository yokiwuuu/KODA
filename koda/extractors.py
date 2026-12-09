import glob
import os

import numpy as np
import open_clip
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, AutoProcessor



def save_coco_features_openclip(
        annotation_file,
        image_dir,
        model_name='ViT-B-16',
        pretrained='laion2b_s34b_b88k',
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract aligned COCO image and caption embeddings with OpenCLIP.
    """


    # Create a model-specific output directory.
    model_tag = f"{model_name.replace('/', '-')}_{pretrained.split('/')[-1]}"
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model and preprocessing transforms.
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    # Collect embeddings and sample IDs.
    img_features = []
    text_features = []
    indices = []

    # Process samples in batches.
    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting OpenCLIP features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_imgs = []
        batch_texts = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            img = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
            batch_imgs.append(img)

            # Use the first caption for each image.
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            text = anns[0]['caption'] if len(anns) > 0 else "no description"
            batch_texts.append(text)

            indices.append(img_id)

        # Encode images.
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=torch.device(device).type == 'cuda'):
            image_input = torch.cat(batch_imgs)
            img_emb = model.encode_image(image_input)
            # img_emb /= img_emb.norm(dim=-1, keepdim=True)
            current_features = img_emb.cpu().numpy()
            img_features.append(current_features)
            # Encode one caption per image.
            text = tokenizer(batch_texts).to(device)
            text_emb = model.encode_text(text)
            # text_emb /= text_emb.norm(dim=-1, keepdim=True)
            current_text = text_emb.cpu().numpy()
            text_features.append(current_text)

            # Save an intermediate file every ten batches.
            if (i // batch_size) % 10 == 0:
                np.savez(os.path.join(feature_path, f'temp_{i}.npz'),
                        img_features=np.concatenate(img_features),
                        text_features=np.concatenate(text_features),
                        indices=np.array(indices))

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    print(f"Final image embedding shape: {final_img.shape}")
    final_text = np.concatenate(text_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            text_features=final_text,
            indices=final_indices)

    # Remove intermediate files.
    for f in os.listdir(feature_path):
        if f.startswith('temp_'):
            os.remove(os.path.join(feature_path, f))

    return final_img, final_text, final_indices


def save_coco_features_clip(
        annotation_file,
        image_dir,
        model_name='ViT-B/32',
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract aligned COCO image and caption embeddings with OpenAI CLIP.

    Args:
        annotation_file: Path to the COCO captions JSON.
        image_dir: Directory containing the images.
        model_name: Supported CLIP model names:
                   - 'ViT-B/32'
                   - 'ViT-B/16'
                   - 'ViT-L/14'
                   - 'RN50'
                   - 'RN101'
        batch_size: Number of samples per batch.
        save_dir: Output directory.
        device: PyTorch device.
    """
    import clip

    # Create the output directory.
    model_tag = f"clip_{model_name.replace('/', '-')}"
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model.
    model, preprocess = clip.load(model_name, device=device)
    model.eval()

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    img_features = []
    text_features = []
    indices = []

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting CLIP features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_imgs = []
        batch_texts = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            image = preprocess(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
            batch_imgs.append(image)

            # Use the first caption for each image.
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            text = anns[0]['caption'] if anns else "no description"
            batch_texts.append(text)

            indices.append(img_id)

        # Extract embeddings.
        with torch.no_grad():
            # Encode images.
            image_input = torch.cat(batch_imgs)
            image_embs = model.encode_image(image_input)
            # image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
            img_features.append(image_embs.cpu().numpy())

            # Encode captions.
            text_tokens = clip.tokenize(batch_texts, truncate=True).to(device)
            text_embs = model.encode_text(text_tokens)
            # text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            text_features.append(text_embs.cpu().numpy())

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    final_text = np.concatenate(text_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            text_features=final_text,
            indices=final_indices)

    print(f"Image features shape: {final_img.shape}")
    print(f"Text features shape: {final_text.shape}")
    print(f"Features saved to {feature_path}")

    return final_img, final_text, final_indices


def save_coco_features_siglip(
        annotation_file,
        image_dir,
        model_name="google/siglip2-base-patch16-224",
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract COCO embeddings with SigLIP from Hugging Face Transformers.
    """

    # Load the model.
    model = AutoModel.from_pretrained(model_name).to(device)
    processor = AutoProcessor.from_pretrained(model_name)

    # Create the output directory.
    model_tag = model_name.replace('/', '-')
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    img_features = []
    text_features = []
    indices = []

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting SigLIP features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_images = []
        batch_texts = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            image = Image.open(img_path).convert('RGB')
            batch_images.append(image)

            # Use the first caption for each image.
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            text = anns[0]['caption'] if anns else ""
            batch_texts.append(text)

            indices.append(img_id)

        # Encode images.
        image_inputs = processor(
            images=batch_images,
            return_tensors="pt",
            padding=True
        ).to(device)
        with torch.no_grad():
            image_embs = model.get_image_features(**image_inputs)
            # image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
            img_features.append(image_embs.cpu().numpy())

        # Encode captions.
        text_inputs = processor(
            text=batch_texts,
            padding="max_length",  # SigLIP uses fixed-length padding.
            return_tensors="pt",
            max_length=64,
            truncation=True
        ).to(device)
        with torch.no_grad():
            text_embs = model.get_text_features(**text_inputs)
            # text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            text_features.append(text_embs.cpu().numpy())

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    final_text = np.concatenate(text_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            text_features=final_text,
            indices=final_indices)

    return final_img, final_text, final_indices


def save_coco_features_siglip2(
        annotation_file,
        image_dir,
        model_name="google/siglip2-base-patch16-256",
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract COCO embeddings with SigLIP2 from Hugging Face Transformers.
    """
    from transformers import AutoTokenizer

    model = AutoModel.from_pretrained(model_name).to(device).eval()
    # Load the image processor and tokenizer separately.
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Create the output directory.
    model_tag = model_name.replace('/', '-')
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    img_features = []
    text_features = []
    indices = []

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting SigLIP2 features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_images = []
        batch_texts = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            image = Image.open(img_path).convert('RGB')
            batch_images.append(image)

            # Use the first caption for each image.
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            text = anns[0]['caption'] if anns else ""
            batch_texts.append(text)

            indices.append(img_id)

        # Encode images.
        image_inputs = image_processor(
            images=batch_images,
            return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            image_embs = model.get_image_features(**image_inputs)
            # image_embs = image_embs / image_embs.norm(dim=-1, keepdim=True)
            img_features.append(image_embs.cpu().numpy())

        # Encode captions.
        text_inputs = tokenizer(
            batch_texts,
            padding="max_length",
            return_tensors="pt",
            max_length=64,
            truncation=True
        ).to(model.device)
        with torch.no_grad():
            text_embs = model.get_text_features(**text_inputs)
            #text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            text_features.append(text_embs.cpu().numpy())

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    final_text = np.concatenate(text_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            text_features=final_text,
            indices=final_indices)

    print(f"Image features shape: {final_img.shape}")
    print(f"Text features shape: {final_text.shape}")
    print(f"Features saved to {feature_path}")

    return final_img, final_text, final_indices


def save_coco_features_blip(
        annotation_file,
        image_dir,
        model_name="Salesforce/blip-itm-base-coco",
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract aligned COCO image and caption embeddings with BLIP.

    Args:
        annotation_file: Path to the COCO captions JSON.
        image_dir: Directory containing the images.
        model_name: Example BLIP model names:
                   - 'Salesforce/blip-itm-base-coco' (trained for image-text matching)
                   - 'Salesforce/blip-itm-large-coco'
                   - 'Salesforce/blip-image-captioning-base'
                   - 'Salesforce/blip-image-captioning-large'
        batch_size: Number of samples per batch.
        save_dir: Output directory.
        device: PyTorch device.

    Returns:
        img_features: Image embeddings (N, D)
        text_features: Caption embeddings (N, D)
        indices: COCO image IDs.
    """
    from transformers import BlipModel

    # Create the output directory.
    model_tag = model_name.replace('/', '-')
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model.
    print(f"Loading BLIP model: {model_name}")
    device = torch.device(device)
    model = BlipModel.from_pretrained(model_name).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name)

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    img_features = []
    text_features = []
    indices = []

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting BLIP features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_images = []
        batch_texts = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            image = Image.open(img_path).convert('RGB')
            batch_images.append(image)

            # Use the first caption for each image.
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            text = anns[0]['caption'] if anns else ""
            batch_texts.append(text)

            indices.append(img_id)

        # Prepare the model inputs.
        inputs = processor(
            images=batch_images,
            text=batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(device)

        with torch.inference_mode():
            # Encode images in the shared embedding space.
            image_embs = model.get_image_features(pixel_values=inputs.pixel_values)

            # Encode captions in the shared embedding space.
            text_embs = model.get_text_features(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask
            )

            # Report embedding dimensions for the first batch.
            if i == 0:
                print(f"[First batch] Image features dim: {image_embs.shape[-1]}")
                print(f"[First batch] Text features dim: {text_embs.shape[-1]}")

            img_features.append(image_embs.cpu().numpy())
            text_features.append(text_embs.cpu().numpy())

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    final_text = np.concatenate(text_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            text_features=final_text,
            indices=final_indices)

    print(f"Image features shape: {final_img.shape}")
    print(f"Text features shape: {final_text.shape}")
    print(f"Features saved to {feature_path}")

    return final_img, final_text, final_indices


def save_coco_features_dinov2(
        annotation_file,
        image_dir,
        model_name='facebook/dinov2-base',
        batch_size=64,
        save_dir='coco_val_features',
        device='cuda'):
    """
    Extract COCO image embeddings with DINOv2.

    Args:
        annotation_file: Path to the COCO captions JSON.
        image_dir: Directory containing the images.
        model_name: Supported DINOv2 model names:
                   - 'facebook/dinov2-small' (dim=384)
                   - 'facebook/dinov2-base' (dim=768)
                   - 'facebook/dinov2-large' (dim=1024)
                   - 'facebook/dinov2-giant' (dim=1536)
        batch_size: Number of samples per batch.
        save_dir: Output directory.
        device: PyTorch device.

    Returns:
        img_features: Image embeddings
        indices: COCO image IDs.
    """

    # Create the output directory.
    model_tag = model_name.replace('/', '-')
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model.
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Load COCO annotations.
    coco = COCO(annotation_file)
    img_ids = coco.getImgIds()

    img_features = []
    indices = []

    for i in tqdm(range(0, len(img_ids), batch_size), desc="Extracting DINOv2 features"):
        batch_ids = img_ids[i:i+batch_size]
        batch_images = []

        # Prepare the batch.
        for img_id in batch_ids:
            # Load the image.
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            image = Image.open(img_path).convert('RGB')
            batch_images.append(image)
            indices.append(img_id)

        # Encode images.
        with torch.no_grad():
            inputs = processor(images=batch_images, return_tensors="pt").to(device)
            outputs = model(**inputs)
            # Use the CLS token as the image embedding.
            features = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_dim)
            img_features.append(features.cpu().numpy())

        # Report progress.
        if (i // batch_size) % 10 == 0:
            print(f"Processed {i+len(batch_ids)}/{len(img_ids)} samples")

    # Combine batches and save embeddings.
    final_img = np.concatenate(img_features)
    final_indices = np.array(indices)

    np.savez(os.path.join(feature_path, 'coco_features.npz'),
            img_features=final_img,
            indices=final_indices)

    print(f"DINOv2 features shape: {final_img.shape}")
    print(f"Features saved to {feature_path}")

    return final_img, final_indices


def save_image_features_dinov2(
        image_dir,
        model_name='facebook/dinov2-base',
        batch_size=64,
        save_dir='features',
        device='cuda',
        image_ext=['.jpg', '.png', '.jpeg']):
    """
    Extract DINOv2 embeddings from an image directory.

    Args:
        image_dir: Directory containing the images.
        model_name: Supported DINOv2 model names:
                   - 'facebook/dinov2-small' (dim=384)
                   - 'facebook/dinov2-base' (dim=768)
                   - 'facebook/dinov2-large' (dim=1024)
                   - 'facebook/dinov2-giant' (dim=1536)
        batch_size: Number of samples per batch.
        save_dir: Output directory.
        device: PyTorch device.
        image_ext: Image filename extensions to include.
    """


    # Create the output directory.
    model_tag = model_name.replace('/', '-')
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model.
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Find image files.
    image_files = []
    for ext in image_ext:
        image_files.extend(glob.glob(os.path.join(image_dir, f'**/*{ext}'), recursive=True))
    image_files = sorted(image_files)

    print(f"Found {len(image_files)} images in {image_dir}")

    # Collect embeddings and filenames.
    img_features = []
    file_paths = []

    # Process samples in batches.
    for i in tqdm(range(0, len(image_files), batch_size), desc="Extracting DINOv2 features"):
        batch_files = image_files[i:i+batch_size]
        batch_imgs = []
        batch_paths = []

        for img_path in batch_files:
            try:
                img = Image.open(img_path).convert('RGB')
                batch_imgs.append(img)
                # Store the path relative to the image directory.
                rel_path = os.path.relpath(img_path, image_dir)
                batch_paths.append(rel_path)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue

        if len(batch_imgs) == 0:
            continue

        # Encode images.
        with torch.no_grad():
            inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
            outputs = model(**inputs)
            features = outputs.last_hidden_state[:, 0, :]  # (batch, hidden_dim)

            img_features.append(features.cpu())
            file_paths.extend(batch_paths)

    # Combine the batches.
    img_features = torch.cat(img_features, dim=0).numpy()

    # Save embeddings.
    save_path = os.path.join(feature_path, 'image_features.npz')
    np.savez(
        save_path,
        img_features=img_features,
        file_paths=np.array(file_paths)
    )

    print(f"Extracted features shape: {img_features.shape}")
    print(f"Features saved to {save_path}")
    return img_features, file_paths


def save_image_features_openclip(
        image_dir,
        model_name='ViT-B-16',
        pretrained='laion2b_s34b_b88k',
        batch_size=64,
        save_dir='features',
        device='cuda',
        image_ext=['.jpg', '.png', '.jpeg']):
    """
    Extract OpenCLIP embeddings from an image directory.

    Args:
        image_dir: Directory containing the images.
        model_name: OpenCLIP model name.
        pretrained: Pretrained checkpoint name.
        batch_size: Number of samples per batch.
        save_dir: Output directory.
        device: PyTorch device.
        image_ext: Image filename extensions to include.
    """

    # Create the output directory.
    model_tag = f"{model_name.replace('/', '-')}_{pretrained.split('/')[-1]}"
    feature_path = os.path.join(save_dir, model_tag)
    os.makedirs(feature_path, exist_ok=True)

    # Load the model.
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    model.eval()

    # Find image files.
    image_files = []
    for ext in image_ext:
        image_files.extend(glob.glob(os.path.join(image_dir, f'**/*{ext}'), recursive=True))
    image_files = sorted(image_files)

    print(f"Found {len(image_files)} images in {image_dir}")

    # Collect embeddings and filenames.
    img_features = []
    file_paths = []  # Relative image paths.

    # Process samples in batches.
    for i in tqdm(range(0, len(image_files), batch_size), desc="Extracting features"):
        batch_files = image_files[i:i+batch_size]
        batch_imgs = []

        for img_path in batch_files:
            try:
                img = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
                batch_imgs.append(img)
                # Store the path relative to the image directory.
                rel_path = os.path.relpath(img_path, image_dir)
                file_paths.append(rel_path)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue

        if len(batch_imgs) == 0:
            continue

        # Encode images.
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=torch.device(device).type == 'cuda'):
            image_input = torch.cat(batch_imgs)
            img_emb = model.encode_image(image_input)
            # img_emb /= img_emb.norm(dim=-1, keepdim=True)
            img_features.append(img_emb.cpu())

    # Combine the batches.
    img_features = torch.cat(img_features, dim=0).numpy()

    # Save embeddings.
    np.savez(
        os.path.join(feature_path, 'image_features.npz'),
        img_features=img_features,
        file_paths=np.array(file_paths)
    )

    print(f"Features saved to {feature_path}")
    return img_features, file_paths
