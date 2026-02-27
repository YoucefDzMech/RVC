import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import depth_pro

def load_and_preprocess_image(image_path, target_size=1536):
    """Load and preprocess an image for Depth Pro model.
    
    Args:
        image_path: Path to the input image
        target_size: Target size for the output image (default: 1536 for Depth Pro)
        
    Returns:
        tuple: (PIL Image, original_dimensions, padding)
    """
    # Load image using OpenCV
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image at {image_path}")
    
    # Convert to RGB (Depth Pro expects RGB)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Get original dimensions
    h, w = image.shape[:2]
    
    # Calculate scale factor to fit the target size while maintaining aspect ratio
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize with high-quality interpolation
    image = cv2.resize(image, (new_w, new_h), 
                      interpolation=cv2.INTER_LANCZOS4)  # Better quality interpolation
    
    # Calculate padding
    pad_h = (target_size - new_h) // 2
    pad_w = (target_size - new_w) // 2
    
    # Pad to make it square using reflection for better edge handling
    padded_image = np.pad(
        image,
        ((pad_h, target_size - new_h - pad_h), 
         (pad_w, target_size - new_w - pad_w), 
         (0, 0)),
        mode='reflect'  # Better than constant for depth estimation
    )
    
    return Image.fromarray(padded_image), (h, w), (pad_h, pad_w)

def visualize_depth(depth, output_path=None, cmap='viridis_r', vmin=None, vmax=None, interactive=False):
    """Visualize depth map and optionally save it or show it interactively.
    
    Args:
        depth: 2D numpy array of depth values
        output_path: If provided, saves the visualization to this path
        cmap: Colormap to use
        vmin: Minimum value for colormap
        vmax: Maximum value for colormap
        interactive: If True, shows an interactive window with depth on hover
    """
    if interactive:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Cursor
        
        fig, ax = plt.subplots(figsize=(12, 10))
        img = ax.imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(img, ax=ax, label='Depth (meters)')
        plt.title('Depth Map - Move mouse to see depth values')
        
        # Add cursor that shows depth values
        cursor = Cursor(ax, useblit=True, color='red', linewidth=1)
        
        # Add text annotation that will show the depth value
        depth_text = ax.text(0.02, 0.02, '', transform=ax.transAxes, 
                           bbox=dict(facecolor='white', alpha=0.7))
        
        def on_mouse_move(event):
            if event.inaxes == ax:
                x, y = int(event.xdata), int(event.ydata)
                if 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]:
                    depth_val = depth[y, x]
                    depth_text.set_text(f'Depth: {depth_val:.2f}m\nX: {x}, Y: {y}')
                else:
                    depth_text.set_text('')
                fig.canvas.draw_idle()
        
        fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        plt.figure(figsize=(10, 10))
        plt.imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(label='Depth (meters)')
        plt.axis('off')
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
            plt.close()
        else:
            plt.show()

def main():
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model, transform = depth_pro.create_model_and_transforms()
    model = model.to(device).eval()
    
    # Process each image in the input directory
    input_dir = "C:\Projects\RVC\our_data_jpg"
    output_dir = "depth_results_"
    os.makedirs(output_dir, exist_ok=True)
    
    for img_name in os.listdir(input_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        print(f"Processing {img_name}...")
        img_path = os.path.join(input_dir, img_name)
        
        # Load and preprocess image
        image, (orig_h, orig_w), (pad_h, pad_w) = load_and_preprocess_image(img_path)
        
        # Transform and add batch dimension
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # iPhone XS Max camera specs (wide-angle)
        focal_length_mm = 4.25  # 4.25mm focal length
        sensor_width_mm = 4.8   # iPhone XS Max sensor width
        
        # Calculate focal length in pixels
        img_width_px = image.width
        focal_length_px = (focal_length_mm * img_width_px) / sensor_width_mm
        f_px = torch.tensor([focal_length_px], device=device)
        print(f"Using focal length: {f_px.item():.2f} pixels (based on iPhone XS Max camera)")
        
        # Run inference
        with torch.no_grad():
            prediction = model.infer(image_tensor, f_px=f_px)
            depth = prediction["depth"].cpu().numpy()
            
            # Handle different depth output shapes
            if len(depth.shape) == 4:
                depth = depth[0, 0]  # Remove batch and channel dimensions
            elif len(depth.shape) == 3:
                depth = depth[0]  # Remove batch dimension
                
        # Remove padding if needed
        if depth.shape[0] > 1:  # Only if depth is 2D
            if pad_h > 0:
                depth = depth[pad_h:-pad_h, :]
            if pad_w > 0:
                depth = depth[:, pad_w:-pad_w]
        
        # Resize back to original dimensions
        depth = cv2.resize(depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        
        # Save depth map
        depth_output_path = os.path.join(output_dir, f"depth_{img_name}")
        np.save(depth_output_path.replace('.jpg', '.npy'), depth)
        
        # Save visualization
        vis_output_path = os.path.join(output_dir, f"vis_{img_name}")
        visualize_depth(
            depth, 
            output_path=vis_output_path,
            vmin=0,  # Minimum depth (0m)
            vmax=10,  # Maximum depth to show (10m)
            interactive=True  # Show interactive window
        )

if __name__ == "__main__":
    main()