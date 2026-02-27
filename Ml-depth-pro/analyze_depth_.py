import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from scipy import ndimage
import time
import json
from tqdm import tqdm

def calculate_metrics(depth_pred, depth_gt=None, mask=None):
    """Calculate various depth estimation metrics.
    
    Args:
        depth_pred (np.array): Predicted depth map
        depth_gt (np.array, optional): Ground truth depth map
        mask (np.array, optional): Mask for valid pixels
        
    Returns:
        dict: Dictionary of calculated metrics
    """
    print("  Starting metrics calculation...")
    metrics = {}
    
    # Basic statistics
    print("  Calculating basic statistics...")
    metrics.update({
        'min_depth': float(depth_pred.min()),
        'max_depth': float(depth_pred.max()),
        'mean_depth': float(depth_pred.mean()),
        'std_depth': float(depth_pred.std()),
        'valid_pixels': int(np.sum(depth_pred > 0))
    })
    
    if depth_gt is not None:
        print("  Ground truth available, calculating comparison metrics...")
        # Ensure same shape
        if depth_pred.shape != depth_gt.shape:
            print(f"  Resizing depth_pred from {depth_pred.shape} to {depth_gt.shape}")
            depth_pred = cv2.resize(depth_pred, (depth_gt.shape[1], depth_gt.shape[0]))
            
        if mask is None:
            mask = depth_gt > 0  # Only evaluate on valid ground truth pixels
            
        # Calculate errors
        print("  Calculating error metrics...")
        diff = depth_pred[mask] - depth_gt[mask]
        abs_diff = np.abs(diff)
        rel_diff = abs_diff / depth_gt[mask]
        
        metrics.update({
            'rmse': float(np.sqrt(np.mean(diff ** 2))),
            'mae': float(np.mean(abs_diff)),
            'rel': float(np.mean(rel_diff)),
            'log10': float(np.mean(np.abs(np.log10(depth_pred[mask] + 1e-10) - 
                                        np.log10(depth_gt[mask] + 1e-10)))),
            'delta1': float((np.maximum(depth_pred[mask]/depth_gt[mask], 
                                      depth_gt[mask]/depth_pred[mask]) < 1.25).mean() * 100),
            'delta2': float((np.maximum(depth_pred[mask]/depth_gt[mask], 
                                      depth_gt[mask]/depth_pred[mask]) < 1.25**2).mean() * 100),
            'delta3': float((np.maximum(depth_pred[mask]/depth_gt[mask], 
                                      depth_gt[mask]/depth_pred[mask]) < 1.25**3).mean() * 100)
        })
    
    # Edge preservation (no GT needed)
    print("  Calculating edge preservation...")
    def sobel(x):
        dx = cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(dx**2 + dy**2)
    
    grad_pred = sobel(depth_pred)
    metrics['edge_preservation'] = float(np.mean(grad_pred))
    
    # Planarity score (variance in local patches) - Skipping for now as it's very slow
    print("  Skipping planarity score calculation for speed...")
    metrics['planarity_score'] = 0.0
    print("  Finished metrics calculation.")
    return metrics

def analyze_depth_map(depth_map_path, original_image_path=None, gt_path=None):
    """Analyze a depth map with comprehensive metrics and visualizations.
    
    Args:
        depth_map_path (str): Path to predicted depth map (.npy, .png, .jpg)
        original_image_path (str, optional): Path to original RGB image
        gt_path (str, optional): Path to ground truth depth map
    """
    print(f"\nStarting analysis of {os.path.basename(depth_map_path)}")
    start_time = time.time()
    
    # Load depth map
    print("Loading depth map...")
    
    # Check file extension and load accordingly
    file_ext = os.path.splitext(depth_map_path)[1].lower()
    
    if file_ext == '.npy':
        depth_map = np.load(depth_map_path, allow_pickle=True)
    elif file_ext in ['.png', '.jpg', '.jpeg']:
        # Read image and convert to grayscale if needed
        depth_map = cv2.imread(depth_map_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if depth_map is None:
            raise ValueError(f"Could not read image file: {depth_map_path}")
        # If image has 3 channels, convert to grayscale
        if len(depth_map.shape) == 3:
            depth_map = cv2.cvtColor(depth_map, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}. Supported formats: .npy, .png, .jpg")
    
    print(f"Depth map loaded. Shape: {depth_map.shape}, Type: {depth_map.dtype}")
    
    # Convert to float32 for consistent processing
    depth_map = depth_map.astype(np.float32)
        
    # Load ground truth if available
    gt_depth = None
    if gt_path and os.path.exists(gt_path):
        print("Loading ground truth...")
        file_ext = os.path.splitext(gt_path)[1].lower()
        
        if file_ext == '.npy':
            gt_depth = np.load(gt_path, allow_pickle=True)
        elif file_ext in ['.png', '.jpg', '.jpeg']:
            # Read image and convert to grayscale if needed
            gt_depth = cv2.imread(gt_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
            if gt_depth is None:
                raise ValueError(f"Could not read ground truth file: {gt_path}")
            # If image has 3 channels, convert to grayscale
            if len(gt_depth.shape) == 3:
                gt_depth = cv2.cvtColor(gt_depth, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported ground truth format: {file_ext}. Supported formats: .npy, .png, .jpg")
        
        print(f"Ground truth loaded. Shape: {gt_depth.shape}, Type: {gt_depth.dtype}")
        
        # Convert to float32 for consistent processing
        gt_depth = gt_depth.astype(np.float32)
    
    # Calculate metrics
    print("Calculating metrics...")
    metrics = calculate_metrics(depth_map, gt_depth)
    print("Metrics calculation complete.")
    
    # Add runtime
    metrics['inference_time'] = time.time() - start_time
    
    # Create visualization with new layout
    if gt_depth is not None:
        # Case 1: With ground truth - use GridSpec for complex layout
        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[0.3, 0.7])
        
        # Create subplots using GridSpec
        ax_hist = fig.add_subplot(gs[0, 0])  # Top-left: Histogram
        ax_original = fig.add_subplot(gs[0, 1])  # Top-right: Original image
        ax_depth = fig.add_subplot(gs[1, 1])  # Bottom-right: Depth map
        ax_error = fig.add_subplot(gs[1, 0])  # Bottom-left: Error map
    else:
        # Case 2: Without ground truth - simpler 2x1 layout
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[0.3, 0.7])
        
        # Create subplots using GridSpec
        ax_hist = fig.add_subplot(gs[0, 0])  # Top-left: Histogram
        ax_original = fig.add_subplot(gs[0, 1])  # Top-right: Original image
        ax_depth = fig.add_subplot(gs[1, 1])  # Bottom-right: Depth map
    
    # Plot 1: Original image (top right)
    if original_image_path and os.path.exists(original_image_path):
        ax_original.imshow(plt.imread(original_image_path))
        ax_original.set_title('Original Image')
        ax_original.axis('off')
    
    # Plot 2: Depth map (bottom right)
    im = ax_depth.imshow(depth_map, cmap='viridis')
    plt.colorbar(im, ax=ax_depth, fraction=0.046, pad=0.04, label='Depth (m)')
    ax_depth.set_title('Predicted Depth')
    ax_depth.axis('off')
    
    # Plot 3: Depth histogram (top left)
    ax_hist.hist(depth_map[depth_map > 0].flatten(), bins=50, color='blue', alpha=0.7)
    ax_hist.set_title('Depth Distribution')
    ax_hist.set_xlabel('Depth (m)')
    ax_hist.set_ylabel('Frequency')
    
    # Add metrics as text box
    metrics_text = (
        f"Min: {metrics['min_depth']:.2f}m\n"
        f"Max: {metrics['max_depth']:.2f}m\n"
        f"Mean: {metrics['mean_depth']:.2f}m\n"
        f"Std: {metrics['std_depth']:.2f}m\n"
        f"Edge: {metrics['edge_preservation']:.4f}"
    )
    ax_hist.text(0.02, 0.98, metrics_text, 
                transform=ax_hist.transAxes,
                verticalalignment='top',
                bbox=dict(facecolor='orange', alpha=0.2, pad=5))
    
    # Plot 4: Error map (bottom left) if ground truth is available
    if gt_depth is not None:
        im = ax_error.imshow(np.abs(depth_map - gt_depth), cmap='plasma')
        plt.colorbar(im, ax=ax_error, fraction=0.046, pad=0.04, label='Absolute Error (m)')
        ax_error.set_title('Error Map')
        ax_error.axis('off')
        
        # Add error metrics as text box
        error_metrics = (
            f"RMSE: {metrics['rmse']:.2f}m\n"
            f"MAE: {metrics['mae']:.2f}m\n"
            f"REL: {metrics['rel']:.3f}\n"
            f"δ1: {metrics['delta1']:.1f}%\n"
            f"δ2: {metrics['delta2']:.1f}%\n"
            f"δ3: {metrics['delta3']:.1f}%"
        )
        ax_error.text(0.02, 0.02, error_metrics, 
                     transform=ax_error.transAxes,
                     verticalalignment='bottom',
                     bbox=dict(facecolor='orange', alpha=0.2, pad=5))
    
    plt.tight_layout()
    
    # Create timestamped output directory
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(os.path.basename(depth_map_path))[0]
    output_dir = os.path.join("analysis_results", f"{timestamp}_{base_name}")
    
    # Create the directory and its parents if they don't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save visualization
    plt.tight_layout()
    output_image_path = os.path.join(output_dir, f"{base_name}_analysis.png")
    plt.savefig(output_image_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save metrics
    output_metrics_path = os.path.join(output_dir, f"{base_name}_metrics.json")
    with open(output_metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save a copy of the input files for reference
    if os.path.exists(depth_map_path):
        import shutil
        shutil.copy2(depth_map_path, os.path.join(output_dir, os.path.basename(depth_map_path)))
    
    print(f"\n{'='*50}")
    print(f"Analysis Results")
    print(f"{'='*50}")
    print(f"Output directory: {os.path.abspath(output_dir)}")
    print(f"- Visualization: {os.path.basename(output_image_path)}")
    print(f"- Metrics: {os.path.basename(output_metrics_path)}")
    print(f"- Input depth map copied to output directory")
    print(f"{'='*50}\n")
    
    return metrics

def analyze_single_image(depth_map_path, image_path=None, gt_path=None):
    """Analyze a single depth map with optional original image and ground truth.
    
    Args:
        depth_map_path (str): Path to the predicted depth map (.npy file)
        image_path (str, optional): Path to the original image
        gt_path (str, optional): Path to the ground truth depth map
    """
    print(f"Starting analysis of {os.path.basename(depth_map_path)}")
    
    # Check if depth map exists
    if not os.path.exists(depth_map_path):
        print(f"Error: Depth map file not found: {depth_map_path}")
        return
    
    # Check if image exists if provided
    if image_path and not os.path.exists(image_path):
        print(f"Warning: Image file not found: {image_path}")
        image_path = None
    
    # Check if ground truth exists if provided
    if gt_path and not os.path.exists(gt_path):
        print(f"Warning: Ground truth file not found: {gt_path}")
        gt_path = None
    
    # Run the analysis
    metrics = analyze_depth_map(depth_map_path, image_path, gt_path)
    return metrics

if __name__ == "__main__":
    import argparse
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Analyze depth maps with optional original images and ground truth.')
    parser.add_argument('depth_map', type=str, help='Path to the predicted depth map (.npy file)')
    parser.add_argument('--image', type=str, help='Path to the original image (optional)', default=None)
    parser.add_argument('--gt', type=str, help='Path to the ground truth depth map (optional)', default=None)
    
    # Parse arguments
    args = parser.parse_args()
    
    # Run analysis
    print("Starting depth map analysis...")
    print(f"Depth map: {args.depth_map}")
    if args.image:
        print(f"Original image: {args.image}")
    if args.gt:
        print(f"Ground truth: {args.gt}")
    
    analyze_single_image(args.depth_map, args.image, args.gt)
    print("Analysis complete!")