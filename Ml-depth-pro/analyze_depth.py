import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

def analyze_depth_map(depth_map_path, original_image_path=None):
    """
    Analyze and visualize a depth map.
    
    Args:
        depth_map_path (str): Path to the .npy depth map file
        original_image_path (str, optional): Path to the original image for comparison
    """
    # Load the depth map
    depth_map = np.load(depth_map_path)
    
    print("\n=== Depth Map Analysis ===")
    print(f"File: {os.path.basename(depth_map_path)}")
    print(f"Shape: {depth_map.shape}")
    print(f"Min depth: {depth_map.min():.2f} meters")
    print(f"Max depth: {depth_map.max():.2f} meters")
    print(f"Average depth: {depth_map.mean():.2f} meters")
    
    # Calculate depth percentiles
    percentiles = [25, 50, 75, 90, 95]
    for p in percentiles:
        print(f"{p}% of pixels are within {np.percentile(depth_map, p):.2f} meters")
    
    # Create figure
    if original_image_path and os.path.exists(original_image_path):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
        original_image = Image.open(original_image_path)
        ax1.imshow(original_image)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # Plot depth map
        im = ax2.imshow(depth_map, cmap='viridis_r', vmin=0, vmax=10)
        ax2.set_title('Depth Map (meters)')
        plt.colorbar(im, ax=ax2)
        
        # Plot histogram
        ax3.hist(depth_map.flatten(), bins=50, range=(0, 10))
        ax3.set_xlabel('Depth (meters)')
        ax3.set_ylabel('Number of pixels')
        ax3.set_title('Depth Distribution')
        
    else:
        fig, (ax2, ax3) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot depth map
        im = ax2.imshow(depth_map, cmap='viridis_r', vmin=0, vmax=10)
        ax2.set_title('Depth Map (meters)')
        plt.colorbar(im, ax=ax2)
        
        # Plot histogram
        ax3.hist(depth_map.flatten(), bins=50, range=(0, 10))
        ax3.set_xlabel('Depth (meters)')
        ax3.set_ylabel('Number of pixels')
        ax3.set_title('Depth Distribution')
    
    plt.tight_layout()
    plt.show()
    
    return depth_map

if __name__ == "__main__":
    # Find all .npy files in the depth_results directory
    depth_results_dir = "depth_results"
    if not os.path.exists(depth_results_dir):
        print(f"Error: Directory '{depth_results_dir}' not found.")
        exit(1)
    
    npy_files = [f for f in os.listdir(depth_results_dir) if f.endswith('.npy')]
    
    if not npy_files:
        print(f"No .npy files found in '{depth_results_dir}'")
        exit(1)
    
    # Analyze each depth map
    for npy_file in npy_files:
        depth_map_path = os.path.join(depth_results_dir, npy_file)
        img_name = npy_file.replace('depth_', '').replace('.npy', '')
        original_img_path = os.path.join("C:\\Projects\\RVC\\our_data_jpg", img_name)
        
        if not os.path.exists(original_img_path):
            original_img_path = None
            print(f"\nOriginal image not found: {img_name}")
        
        try:
            _ = analyze_depth_map(depth_map_path, original_img_path)
        except Exception as e:
            print(f"\nError processing {npy_file}: {str(e)}")
        
        input("Press Enter to analyze next image or Ctrl+C to exit...")
