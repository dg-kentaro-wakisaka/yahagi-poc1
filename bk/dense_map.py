from bp_metrics.metrics import calculate_density
from PIL import Image
import cv2
import numpy as np

# Load and process image
image = Image.open('test_6.png')
average_density, density_map = calculate_density(image)

# Load original image with OpenCV for overlay
img_original = cv2.imread('test_6.png', cv2.IMREAD_COLOR)
original_height, original_width = img_original.shape[:2]

# Convert density_map to uint8 format for cv2.applyColorMap
# Normalize to 0-255 range
print(density_map.min())
print(density_map.max())
density_map = np.clip(density_map, 0, 0.14933838)
density_normalized = ((density_map - density_map.min()) / (density_map.max() - density_map.min()) * 255).astype('uint8')
heatmap_color = cv2.applyColorMap(density_normalized, cv2.COLORMAP_JET)

# Resize heatmap to match original image dimensions
heatmap_resized = cv2.resize(heatmap_color, (original_width, original_height), interpolation=cv2.INTER_LINEAR)

# Create overlay with transparency
alpha = 0.2  # Heatmap transparency (0.0 = transparent, 1.0 = opaque)
overlay = cv2.addWeighted(img_original, 1 - alpha, heatmap_resized, alpha, 0)

print(f"Average density: {average_density}")
print(f"Density map shape: {density_map.shape}")
print(f"Density range: {density_map.min():.3f} - {density_map.max():.3f}")
print(f"Original image size: {original_width}x{original_height}")

# Save outputs
cv2.imwrite('density_heatmap.png', heatmap_resized)  # Heatmap only
cv2.imwrite('density_overlay.png', overlay)  # Original + heatmap overlay
print("Saved: density_heatmap.png (heatmap only)")
print("Saved: density_overlay.png (original + heatmap overlay)")
