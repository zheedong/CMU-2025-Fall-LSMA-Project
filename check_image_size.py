from model.vision_encoders import VisionEncoderWrapper
import torch



a = VisionEncoderWrapper(vision_encoder_name="vggt")
print(a.vision_encoder.aggregator.image_size)