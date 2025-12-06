"""
Quick start script for Colab - AV-VRVQ Multi-modal Audio Codec
Run this in Colab to quickly test the model
"""
import torch
import torchaudio
from pathlib import Path
import sys

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from models.dac_vrvq import DAC_VRVQ

def quick_test():
    """Quick test of AV-VRVQ model"""
    print("=" * 50)
    print("AV-VRVQ Multi-modal Audio Codec - Quick Test")
    print("=" * 50)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Test 1: Audio-only mode (backward compatible)
    print("\n[Test 1] Audio-only mode (backward compatible)")
    model_audio = DAC_VRVQ(
        model_type="VBR",
        use_multimodal=False,
        level_min=0.125,
        level_max=6.0,
    ).to(device)
    print("✓ Audio-only model created")
    
    # Test 2: Multi-modal mode with simple extractor
    print("\n[Test 2] Multi-modal mode (simple extractor)")
    model_multimodal = DAC_VRVQ(
        model_type="VBR",
        use_multimodal=True,
        video_extractor_type="simple",
        fusion_method="concat",
        level_min=0.125,
        level_max=6.0,
    ).to(device)
    print("✓ Multi-modal model created")
    
    # Test 3: Create dummy audio and video
    print("\n[Test 3] Testing with dummy data")
    sample_rate = 44100
    duration = 1.0  # 1 second
    audio_length = int(sample_rate * duration)
    
    # Dummy audio: (1, 1, T)
    dummy_audio = torch.randn(1, 1, audio_length).to(device)
    
    # Dummy video: (1, T, C, H, W) - 25 fps, 1 second = 25 frames
    num_video_frames = 25
    dummy_video = torch.randn(1, num_video_frames, 3, 224, 224).to(device)
    
    print(f"  Audio shape: {dummy_audio.shape}")
    print(f"  Video shape: {dummy_video.shape}")
    
    # Test encoding/decoding
    model_multimodal.eval()
    with torch.no_grad():
        # Encode with video
        encoded = model_multimodal.encode(
            dummy_audio,
            level=1.0,
            video_data=dummy_video
        )
        print(f"  Encoded importance map shape: {encoded['imp_map'].shape if encoded.get('imp_map') is not None else 'N/A'}")
        
        # Decode
        reconstructed = model_multimodal.decode(encoded["z_q"])
        print(f"  Reconstructed audio shape: {reconstructed.shape}")
    
    print("\n✓ All tests passed!")
    print("\n" + "=" * 50)
    print("Next steps:")
    print("1. Load your audio/video data")
    print("2. Train with: python scripts/train_colab.py --use_multimodal ...")
    print("3. Inference with: python scripts/inference_colab.py ...")
    print("=" * 50)

if __name__ == "__main__":
    quick_test()

