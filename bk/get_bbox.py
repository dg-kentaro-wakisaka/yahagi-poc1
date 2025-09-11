import cv2
import numpy as np
import pyperclip
import sys
from pathlib import Path

class BBoxSelector:
    def __init__(self, image_path):
        self.image_path = Path(image_path)
        self.image = cv2.imread(str(self.image_path))
        if self.image is None:
            print(f"Error: Cannot load image from {image_path}")
            sys.exit(1)

        self.original_image = self.image.copy()
        self.window_name = "BBox Selector - RIGHT/LEFT: navigate, 'r': reset, 'c': copy, 'q': quit"
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.current_bbox = None

        # Get list of image files in the same directory
        self.image_files = self.get_image_files_in_directory()
        self.current_index = self.image_files.index(self.image_path)
        print(f"\nFile {self.current_index + 1} of {len(self.image_files)}: {self.image_path.name}")

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                self.draw_rectangle()

        elif event == cv2.EVENT_RBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            self.draw_rectangle()
            self.calculate_bbox()

    def draw_rectangle(self):
        self.image = self.original_image.copy()

        # Always display current filename
        filename_text = f"File: {self.image_path.name} ({self.current_index + 1}/{len(self.image_files)})"
        cv2.putText(self.image, filename_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if self.start_point and self.end_point:
            cv2.rectangle(self.image, self.start_point, self.end_point, (0, 255, 0), 4)

            # Draw coordinates
            x1, y1 = self.start_point
            x2, y2 = self.end_point
            x = min(x1, x2)
            y = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)

            # Display bbox info
            bbox_text = f"BBox: x:{x}, y:{y}, w:{w}, h:{h}"
            cv2.putText(self.image, bbox_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    def calculate_bbox(self):
        if self.start_point and self.end_point:
            x1, y1 = self.start_point
            x2, y2 = self.end_point
            x = min(x1, x2)
            y = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            self.current_bbox = (x, y, w, h)
            print(f"BBox: x={x}, y={y}, w={w}, h={h}")

    def copy_to_clipboard(self):
        if self.current_bbox:
            x, y, w, h = self.current_bbox
            bbox_str = f"{x}\t{y}\t{w}\t{h}"
            pyperclip.copy(bbox_str)
            print(f"Copied to clipboard (tab-separated): {bbox_str}")

            # Also display in different formats
            print(f"Format 1 (tab-separated): {bbox_str}")
            print(f"Format 2 (x1,y1,x2,y2): {x},{y},{x+w},{y+h}")
            print(f"Format 3 ([x, y, w, h]): [{x}, {y}, {w}, {h}]")
        else:
            print("No bbox selected yet")

    def get_image_files_in_directory(self):
        """Get all image files in the same directory as the current image."""
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
        directory = self.image_path.parent
        image_files = sorted([
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ])
        return image_files

    def load_next_image(self):
        """Load the next image in the directory."""
        if len(self.image_files) <= 1:
            print("No other images in directory")
            return False

        self.current_index = (self.current_index + 1) % len(self.image_files)
        self.image_path = self.image_files[self.current_index]

        new_image = cv2.imread(str(self.image_path))
        if new_image is None:
            print(f"Error: Cannot load image from {self.image_path}")
            return False

        self.image = new_image
        self.original_image = self.image.copy()
        self.start_point = None
        self.end_point = None
        self.current_bbox = None

        print(f"\nFile {self.current_index + 1} of {len(self.image_files)}: {self.image_path.name}")
        return True

    def load_previous_image(self):
        """Load the previous image in the directory."""
        if len(self.image_files) <= 1:
            print("No other images in directory")
            return False

        self.current_index = (self.current_index - 1) % len(self.image_files)
        self.image_path = self.image_files[self.current_index]

        new_image = cv2.imread(str(self.image_path))
        if new_image is None:
            print(f"Error: Cannot load image from {self.image_path}")
            return False

        self.image = new_image
        self.original_image = self.image.copy()
        self.start_point = None
        self.end_point = None
        self.current_bbox = None

        print(f"\nFile {self.current_index + 1} of {len(self.image_files)}: {self.image_path.name}")
        return True

    def reset(self):
        self.image = self.original_image.copy()
        # Always display current filename even after reset
        filename_text = f"File: {self.image_path.name} ({self.current_index + 1}/{len(self.image_files)})"
        cv2.putText(self.image, filename_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        self.start_point = None
        self.end_point = None
        self.current_bbox = None
        print("Reset")

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        # Set window size to 1920x1080
        cv2.resizeWindow(self.window_name, 1920, 1080)

        print("\n=== BBox Selector ===")
        print("Instructions:")
        print("- Right-click and drag to select a bounding box")
        print("- Press 'c' to copy bbox to clipboard (tab-separated: x\\ty\\tw\\th)")
        print("- Press 'r' to reset selection")
        print("- Press RIGHT ARROW for next image, LEFT ARROW for previous image")
        print("- Press 'q' or ESC to quit")
        print("====================\n")

        while True:
            cv2.imshow(self.window_name, self.image)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            elif key == ord('r'):
                self.reset()
            elif key == ord('c'):
                self.copy_to_clipboard()
            elif key == 83:  # Right arrow key
                self.load_next_image()
            elif key == 81:  # Left arrow key
                self.load_previous_image()

        cv2.destroyAllWindows()

def main():
    if len(sys.argv) < 2:
        print("\n" + "="*50)
        print("BBox Selector - Image Path Required")
        print("="*50)
        print("\nUsage: python get_bbox.py <image_path>")
        print("\nExample:")
        print("  python get_bbox.py image.png")
        print("  python get_bbox.py ./data/sample.jpg")
        print("\nSupported formats: PNG, JPG, JPEG, BMP, TIFF")
        print("\nTo use: Drag an image file to terminal or type path")
        print("="*50 + "\n")

        # Wait for user input
        image_path_str = input("Enter image path (or drag & drop file here): ").strip()

        # Remove quotes if present (from drag & drop)
        if image_path_str.startswith('"') and image_path_str.endswith('"'):
            image_path_str = image_path_str[1:-1]
        elif image_path_str.startswith("'") and image_path_str.endswith("'"):
            image_path_str = image_path_str[1:-1]

        image_path = Path(image_path_str)
    else:
        image_path = Path(sys.argv[1])

    if not image_path.exists():
        print(f"Error: Image file '{image_path}' not found")
        sys.exit(1)

    selector = BBoxSelector(image_path)
    selector.run()

if __name__ == "__main__":
    main()