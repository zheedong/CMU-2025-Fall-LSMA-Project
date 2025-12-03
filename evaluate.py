import os
import torch
import tensorflow as tf
import numpy as np
import json
import yaml  # Requires: pip install pyyaml
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from torchvision import transforms

# Import your model definition components
# Assuming these are available in your environment
from model.vision_encoders import VisionEncoderWrapper
from lightning import LightningModule

# ==========================================
# 1. SETUP: TF Memory Management
# ==========================================
try:
    tf.config.set_visible_devices([], 'GPU')
    visible_devices = tf.config.get_visible_devices()
    print(f"TensorFlow visible devices: {visible_devices}")
except Exception as e:
    print(f"Could not hide GPU from TensorFlow: {e}")

# ==========================================
# 2. MODEL DEFINITION
# ==========================================
class LLaVAEvalModule(LightningModule):
    def __init__(self, config, vision_model, text_tokenizer, text_model):
        super().__init__()
        self.config = config
        self.text_tokenizer = text_tokenizer
        self.text_model = text_model
        self.vision_model = vision_model
        
        # Determine hidden sizes from config
        lm_hidden_size = self.text_model.config.hidden_size
        
        # robustly get vision hidden size (fallback to 1024 if missing)
        vision_hidden_size = config.get("vision_hidden_size", 1024) 
        
        print(f"Initializing Projection: Vision ({vision_hidden_size}) -> Text ({lm_hidden_size})")
        self.vision_proj = torch.nn.Linear(vision_hidden_size, lm_hidden_size)

    def encode_image(self, pixel_values):
        vision_out = self.vision_model(pixel_values)
        from einops import rearrange
        if isinstance(vision_out, torch.Tensor) and vision_out.dim() == 4:
            try:
                vision_out = rearrange(vision_out, "b 1 patch dim -> b patch dim")
            except:
                vision_out = rearrange(vision_out, "b c h w -> b (h w) c")
        if hasattr(vision_out, "last_hidden_state"):
            vision_out = vision_out.last_hidden_state
        return vision_out

    def generate(self, pixel_values, question_text, max_new_tokens=50):
        device = self.text_model.device
        with torch.no_grad():
            vision_tokens = self.encode_image(pixel_values.to(device)) 
            vision_embeds = self.vision_proj(vision_tokens)

        # Basic Prompt Template
        prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nImage: <image>\n{question_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        inputs = self.text_tokenizer(prompt, return_tensors="pt").to(device)
        input_ids = inputs.input_ids
        input_embeds = self.text_model.get_input_embeddings()(input_ids)
        combined_embeds = torch.cat([vision_embeds, input_embeds], dim=1)
        
        attention_mask = inputs.attention_mask
        vision_mask = torch.ones((vision_embeds.shape[0], vision_embeds.shape[1]), device=device)
        combined_mask = torch.cat([vision_mask, attention_mask], dim=1)

        generated_ids = self.text_model.generate(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.text_tokenizer.pad_token_id,
            eos_token_id=self.text_tokenizer.eos_token_id,
            do_sample=False,
            use_cache=True
        )

        output_text = self.text_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return output_text

# ==========================================
# 3. DATASET LOADING
# ==========================================
def parse_example(example_proto):
    feature_description = {
        'answer': tf.io.FixedLenFeature([], tf.string),
        'image/encoded': tf.io.VarLenFeature(tf.string),
        'question': tf.io.FixedLenFeature([], tf.string)
    }
    parsed = tf.io.parse_single_example(example_proto, feature_description)
    parsed['image/encoded'] = tf.sparse.to_dense(parsed['image/encoded'])
    return parsed

def get_eval_dataset(tfrecord_path):
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_example)
    return dataset

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 4. MAIN EVALUATION LOOP
# ==========================================
def main():
    # --- Paths definition ---
    TFRECORD_PATH = '/home/whwjdqls99/CMU-2025-Fall-LSMA-Project/ERQA/data/erqa.tfrecord'
    SNAPSHOT_DIR = '/home/whwjdqls99/.cache/huggingface/hub/models--zheedong--CMU-2025-LSMA/snapshots/8bd65129f0a31bbf5eb5c0d1d7f12d34c7aa98db/CLIP_last_layer'
    
    CONFIG_JSON_PATH = os.path.join(SNAPSHOT_DIR, 'config.json')
    HPARAMS_YAML_PATH = os.path.join(SNAPSHOT_DIR, 'hparams.yaml')
    CHECKPOINT_PATH = os.path.join(SNAPSHOT_DIR, 'checkpoints/epoch=0-step=68000.ckpt')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on {device}")

    # --- Load Configuration ---
    print(f"Loading configs from {SNAPSHOT_DIR}...")
    
    # 1. Load config.json
    config_data = {}
    if os.path.exists(CONFIG_JSON_PATH):
        with open(CONFIG_JSON_PATH, 'r') as f:
            config_data = json.load(f)
            print("Loaded config.json")
    else:
        print(f"Warning: {CONFIG_JSON_PATH} not found.")

    # 2. Load hparams.yaml and merge
    # hparams usually contains the training args like vision_hidden_size, model names
    if os.path.exists(HPARAMS_YAML_PATH):
        with open(HPARAMS_YAML_PATH, 'r') as f:
            hparams_data = yaml.safe_load(f)
            print("Loaded hparams.yaml")
            # Merge hparams into config (hparams takes precedence usually)
            config_data.update(hparams_data)
    else:
        print(f"Warning: {HPARAMS_YAML_PATH} not found.")

    # Print config keys to help debug if something is missing
    print(f"Final Config Keys: {list(config_data.keys())}")

    # --- Extract Key Parameters (with fallbacks if keys differ) ---
    # Adjust these keys based on what your yaml actually calls them
    lm_model_name = config_data.get("lm_model_name", "meta-llama/Meta-Llama-3-8B-Instruct")
    vision_encoder_name = config_data.get("vision_encoder_name", "vggt") # or 'vision_model_name'
    
    # --- Load Models ---
    print(f"Loading Tokenizer: {lm_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(lm_model_name)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Vision Encoder: {vision_encoder_name}")
    vision_encoder = VisionEncoderWrapper(vision_encoder_name=vision_encoder_name)
    
    print(f"Loading Text Model: {lm_model_name}")
    text_model = AutoModelForCausalLM.from_pretrained(
        lm_model_name, 
        torch_dtype=torch.bfloat16, 
        device_map=device
    )

    print("Instantiating Evaluation Module...")
    # Pass the loaded config_data dictionary
    model = LLaVAEvalModule(config_data, vision_encoder, tokenizer, text_model)
    
    # --- Load Weights ---
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading weights from {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        state_dict = checkpoint['state_dict']
        
        # Handle state dict key mismatches if necessary
        model.load_state_dict(state_dict, strict=False) 
    else:
        print(f"Checkpoint not found at {CHECKPOINT_PATH}")
        print("Running with initialized weights (random or pre-trained base only).")

    model.to(device)
    model.eval()

    # --- Run Inference ---
    dataset = get_eval_dataset(TFRECORD_PATH)
    results = []
    
    print("Starting Inference...")
    for i, example in tqdm(enumerate(dataset)):
        question = example['question'].numpy().decode('utf-8')
        answer_gt = example['answer'].numpy().decode('utf-8')
        images_encoded = example['image/encoded'].numpy()
        
        if len(images_encoded) > 0:
            img_tensor_tf = tf.io.decode_image(images_encoded[0], channels=3)
            img_pil = Image.fromarray(img_tensor_tf.numpy())
            
            pixel_values = eval_transform(img_pil).unsqueeze(0).to(device)
            
            try:
                prediction = model.generate(pixel_values, question)
                pred_text = prediction[0] 
                
                print(f"\nQ: {question}")
                print(f"GT: {answer_gt}")
                print(f"Pred: {pred_text}")
                
                results.append({
                    "question": question,
                    "ground_truth": answer_gt,
                    "prediction": pred_text
                })
            except Exception as e:
                print(f"Error generating for index {i}: {e}")

        if i >= 10: break

if __name__ == "__main__":
    main()