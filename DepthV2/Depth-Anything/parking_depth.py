import os
import sys

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Standard imports
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import json
from scipy import ndimage
from torchvision.transforms import Compose
from tqdm import tqdm

# Local imports
from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet

# Global variables for mouse callback
current_pos = (0, 0)
depth_value = 0.0

# Mouse callback function
def mouse_callback(event, x, y, flags, param):
    global current_pos, depth_value
    current_pos = (x, y)
    if 'depth_map' in param and param['depth_map'] is not None:
        h, w = param['depth_map'].shape[:2]
        if 0 <= y < h and 0 <= x < w:
            depth_value = param['depth_map'][y, x]
            param['depth_value'] = depth_value

def calculate_metrics(depth_pred, depth_gt=None, mask=None):
    """Calculate various depth estimation metrics.
    
    Args:
        depth_pred (np.array): Predicted depth map
        depth_gt (np.array, optional): Ground truth depth map
        mask (np.array, optional): Mask for valid pixels
        
    Returns:
        dict: Dictionary of calculated metrics
    """
    metrics = {}
    
    # Basic statistics
    metrics.update({
        'min_depth': float(depth_pred.min()),
        'max_depth': float(depth_pred.max()),
        'mean_depth': float(depth_pred.mean()),
        'std_depth': float(depth_pred.std()),
        'valid_pixels': int(np.sum(depth_pred > 0))
    })
    
    if depth_gt is not None:
        # Ensure same shape
        if depth_pred.shape != depth_gt.shape:
            depth_pred = cv2.resize(depth_pred, (depth_gt.shape[1], depth_gt.shape[0]))
            
        if mask is None:
            mask = depth_gt > 0  # Only evaluate on valid ground truth pixels
            
        # Calculate errors
        diff = depth_pred[mask] - depth_gt[mask]
        abs_diff = np.abs(diff)
        rel_diff = abs_diff / (depth_gt[mask] + 1e-8)  # Avoid division by zero
        
        metrics.update({
            'rmse': float(np.sqrt(np.mean(diff ** 2))),
            'abs_rel': float(np.mean(rel_diff)),
            'sq_rel': float(np.mean(rel_diff ** 2)),
            'a1': float(np.mean(rel_diff < 0.25 ** 1)),
            'a2': float(np.mean(rel_diff < 0.25 ** 2)),
            'a3': float(np.mean(rel_diff < 0.25 ** 3)),
        })
    
    return metrics

def visualize_depth(depth_map, window_name='Depth Map', interactive=True, output_path=None):
    """Visualize depth map with color map and distance display."""
    # Normalize for visualization
    depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    
    # Create a copy for display
    display = depth_colored.copy()
    
    # Add color bar
    color_bar = np.zeros((depth_map.shape[0], 30, 3), dtype=np.uint8)
    for i in range(depth_map.shape[0]):
        v = int((1 - i / depth_map.shape[0]) * 255)
        color_bar[i, :, :] = (v, v, v)
    color_bar = cv2.applyColorMap(color_bar, cv2.COLORMAP_INFERNO)
    
    # Add text to color bar
    max_depth = np.max(depth_map)
    cv2.putText(color_bar, f"{max_depth:.1f}m", (5, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(color_bar, f"{0:.1f}m", (5, depth_map.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Combine image and color bar
    display = np.hstack((display, color_bar))
    
    # Save if output path is provided
    if output_path:
        cv2.imwrite(output_path, display)
    
    if interactive:
        # Create window and set mouse callback
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1000, 800)
        
        # Create callback parameters
        callback_params = {'depth_map': depth_map, 'depth_value': 0.0}
        cv2.setMouseCallback(window_name, mouse_callback, callback_params)
        
        # Main loop for interactive display
        while True:
            # Create a copy for display with current position info
            display_copy = display.copy()
            
            # Add distance text
            text = f"Distance: {callback_params['depth_value']:.2f}m"
            cv2.putText(display_copy, text, (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Show the image
            cv2.imshow(window_name, display_copy)
            
            # Check for key press
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC or 'q' to quit
                break
        
        cv2.destroyAllWindows()
    
    return display

# Configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_VARIANT = 'vits'  # Options: 'vits' (small), 'vitb' (base), 'vitl' (large)
MODEL_PATHS = {
    'vits': 'checkpoints/depth_anything_v2_vits.pth',
    'vitb': 'checkpoints/depth_anything_v2_vitb.pth',
    'vitl': 'checkpoints/depth_anything_v2_vitl.pth'
}
MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitl': {'encoder': 'vitl', 'features': 64, 'out_channels': [48, 96, 192, 384]}
}

# Input/Output directories
IMAGE_DIR = "parking_images"
OUTPUT_DIR = "depth_results"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Verify model exists
if not os.path.exists(MODEL_PATHS[MODEL_VARIANT]):
    raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATHS[MODEL_VARIANT]}")

print(f"Using {MODEL_VARIANT.upper()} model variant")
print(f"Using device: {DEVICE}")

# Initialize model
config = MODEL_CONFIGS[MODEL_VARIANT]
model = DepthAnythingV2(
    encoder=config['encoder'],
    features=config['features'],
    out_channels=config['out_channels']
)
model.load_state_dict(torch.load(MODEL_PATHS[MODEL_VARIANT], map_location='cpu'), strict=True)
model = model.to(DEVICE).eval()

# Define transforms
transform = Compose([
    Resize(width=518, height=518, resize_target=False, keep_aspect_ratio=True),
    NormalizeImage(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    PrepareForNet()
])

def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Verify model exists
    if not os.path.exists(MODEL_PATHS[MODEL_VARIANT]):
        raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATHS[MODEL_VARIANT]}")

    print(f"Using {MODEL_VARIANT.upper()} model variant")
    print(f"Using device: {DEVICE}")

    # Initialize model
    config = MODEL_CONFIGS[MODEL_VARIANT]
    model = DepthAnythingV2(
        encoder=config['encoder'],
        features=config['features'],
        out_channels=config['out_channels']
    )
    model.load_state_dict(torch.load(MODEL_PATHS[MODEL_VARIANT], map_location='cpu'), strict=True)
    model = model.to(DEVICE).eval()

    # Process each image
    image_files = list(Path(IMAGE_DIR).glob('*'))
    for img_path in tqdm(image_files, desc="Processing images"):
        if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue
            
        print(f"\nProcessing {img_path.name}...")
        
        # Load image using OpenCV (BGR format)
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        
        # Predict depth using the model's inference method
        with torch.no_grad():
            depth = model.infer_image(image)
        
        # Convert to meters (assuming the model outputs relative depth in [0, 1])
        # You may need to adjust this scaling factor based on your specific use case
        depth_meters = depth * 10.0  # Scale factor - adjust as needed
        
        # Calculate metrics
        metrics = calculate_metrics(depth_meters)
        print("\nDepth Statistics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
        
        # Save metrics to file
        metrics_path = os.path.join(OUTPUT_DIR, f"{img_path.stem}_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Create visualizations
        output_path = os.path.join(OUTPUT_DIR, f"{img_path.stem}_depth.png")
        
        # Interactive visualization
        print("\nInteractive visualization:")
        print("- Move mouse over the image to see distance values")
        print("- Press 'q' or ESC to close the window and continue")
        
        # Show interactive visualization
        visualize_depth(depth_meters, 
                       window_name=f'Depth Map - {img_path.name}',
                       interactive=True,
                       output_path=output_path)
        
        # Save depth map as numpy array for further analysis
        np.save(os.path.join(OUTPUT_DIR, f"{img_path.stem}_depth.npy"), depth_meters)
        
        print(f"\nSaved results to {output_path}")

    print("\nProcessing complete!")
    print(f"Results saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()