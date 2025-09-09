#!/usr/bin/env python3

"""
Scrollable RF Spectrum YOLO Dataset Visualizer
Browse through RF spectrum samples with ROI overlays using simple keyboard navigation
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import matplotlib.widgets as widgets
import os
import glob
import random
from pathlib import Path
import argparse

class ScrollableRFVisualizer:
    def __init__(self, dataset_path="yolo_dataset", dataset_split='train'):
        self.dataset_path = dataset_path
        self.dataset_split = dataset_split
        self.classes_file = os.path.join(dataset_path, "classes.txt")
        
        # Load class names
        self.class_names = self.load_classes()
        
        # Color map for different RF signal types
        self.class_colors = {
            0: '#FF6B6B',  # AM - Red
            1: '#4ECDC4',  # FM - Teal
            2: '#45B7D1',  # CW - Blue
            3: '#96CEB4',  # LSB - Green
            4: '#FFEAA7',  # USB - Yellow
            5: '#DDA0DD',  # OFDM - Plum
            6: '#FFA07A'   # DVBT - Light Salmon
        }
        
        # RF signal descriptions
        self.class_descriptions = {
            0: "Amplitude Modulation",
            1: "Frequency Modulation", 
            2: "Continuous Wave",
            3: "Lower Side Band",
            4: "Upper Side Band",
            5: "OFDM",
            6: "Digital Video Broadcasting"
        }
        
        # Initialize dataset
        self.current_index = 0
        self.load_dataset()
        
        # ROI visibility toggle
        self.show_roi = True
        
        # Matplotlib setup
        self.fig = None
        self.ax = None
        self.text_info = None
        
    def load_classes(self):
        """Load class names from classes.txt"""
        try:
            with open(self.classes_file, 'r') as f:
                classes = [line.strip() for line in f.readlines() if line.strip()]
            return classes
        except FileNotFoundError:
            print(f"Warning: {self.classes_file} not found. Using default classes.")
            return ['am', 'fm', 'cw', 'lsb', 'usb', 'ofdm', 'dvbt']
    
    def load_dataset(self):
        """Load dataset file paths"""
        self.images_path = os.path.join(self.dataset_path, 'images', self.dataset_split)
        self.labels_path = os.path.join(self.dataset_path, 'labels', self.dataset_split)
        
        # Get list of image files
        self.image_files = sorted(glob.glob(os.path.join(self.images_path, '*.png')))
        self.total_samples = len(self.image_files)
        
        if self.total_samples == 0:
            raise ValueError(f"No images found in {self.images_path}")
        
        print(f"📊 Loaded {self.total_samples} samples from {self.dataset_split} set")
        print(f"📁 Dataset: {self.dataset_path}")
        print(f"🎯 Classes: {', '.join(self.class_names)}")
    
    def parse_yolo_annotation(self, label_file):
        """Parse YOLO format annotation file"""
        annotations = []
        
        if not os.path.exists(label_file):
            return annotations
            
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    center_x = float(parts[1])
                    center_y = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    annotations.append({
                        'class_id': class_id,
                        'center_x': center_x,
                        'center_y': center_y,
                        'width': width,
                        'height': height
                    })
        
        return annotations
    
    def yolo_to_pixel_coords(self, annotation, img_width, img_height):
        """Convert YOLO normalized coordinates to pixel coordinates"""
        center_x = annotation['center_x'] * img_width
        center_y = annotation['center_y'] * img_height
        width = annotation['width'] * img_width
        height = annotation['height'] * img_height
        
        # Calculate top-left corner
        x1 = center_x - width / 2
        y1 = center_y - height / 2
        x2 = center_x + width / 2
        y2 = center_y + height / 2
        
        return {
            'x1': max(0, int(x1)),
            'y1': max(0, int(y1)),
            'x2': min(img_width, int(x2)),
            'y2': min(img_height, int(y2)),
            'width': int(width),
            'height': int(height)
        }
    
    def get_current_sample_info(self):
        """Get information about current sample"""
        if self.total_samples == 0:
            return None, [], {}
            
        image_file = self.image_files[self.current_index]
        base_name = os.path.splitext(os.path.basename(image_file))[0]
        label_file = os.path.join(self.labels_path, f"{base_name}.txt")
        
        # Parse annotations
        annotations = self.parse_yolo_annotation(label_file)
        
        # Count classes
        class_counts = {}
        for annotation in annotations:
            class_id = annotation['class_id']
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}"
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return image_file, annotations, class_counts
    
    def update_display(self):
        """Update the visualization display"""
        image_file, annotations, class_counts = self.get_current_sample_info()
        
        if image_file is None:
            return
        
        # Load image
        image = cv2.imread(image_file, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Error: Could not load image {image_file}")
            return
            
        img_height, img_width = image.shape
        base_name = os.path.splitext(os.path.basename(image_file))[0]
        
        # Clear previous plot
        self.ax.clear()
        
        # Display spectrogram
        im = self.ax.imshow(image, cmap='viridis', aspect='auto', origin='lower')
        
        # Remove previous ROI patches
        for patch in list(self.ax.patches):
            patch.remove()
        
        # Draw bounding boxes and labels (only if ROI is enabled)
        legend_elements = []
        
        if self.show_roi:
            for i, annotation in enumerate(annotations):
                class_id = annotation['class_id']
                coords = self.yolo_to_pixel_coords(annotation, img_width, img_height)
                
                # Get color and class info
                color = self.class_colors.get(class_id, '#FFFFFF')
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class_{class_id}"
                
                # Draw rectangle
                rect = Rectangle(
                    (coords['x1'], coords['y1']), 
                    coords['width'], 
                    coords['height'],
                    linewidth=2,
                    edgecolor=color,
                    facecolor='none',
                    alpha=0.8
                )
                self.ax.add_patch(rect)
                
                # Add label
                label_text = f"{class_name.upper()}"
                self.ax.text(
                    coords['x1'], 
                    coords['y1'] - 5,
                    label_text,
                    color=color,
                    fontsize=9,
                    fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='black', alpha=0.7)
                )
                
                # Add to legend (only first occurrence of each class)
                if class_name not in [elem.get_label() for elem in legend_elements]:
                    legend_elements.append(
                        patches.Patch(color=color, label=f"{class_name.upper()}")
                    )
        
        # Set title and labels
        roi_status = "ROI ON" if self.show_roi else "ROI OFF"
        title = f"RF Spectrum - Sample {self.current_index}/{self.total_samples-1} ({base_name}) - {len(annotations)} signals - {roi_status}"
        self.ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        self.ax.set_xlabel('Time (samples)', fontsize=12)
        self.ax.set_ylabel('Frequency (bins)', fontsize=12)
        
        # Add legend (only if ROI is shown and there are legend elements)
        if self.show_roi and legend_elements:
            self.ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.0))
        
        # Update info text
        info_text = f"Split: {self.dataset_split.upper()} | "
        info_text += f"Index: {self.current_index} | "
        info_text += f"Signals: {len(annotations)}"
        
        if class_counts:
            info_text += " | Types: " + ", ".join([f"{name}({count})" for name, count in class_counts.items()])
        
        # Update or create info text
        if hasattr(self, 'info_text_obj') and self.info_text_obj:
            self.info_text_obj.remove()
        
        self.info_text_obj = self.fig.text(0.02, 0.02, info_text, fontsize=10, 
                                          bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))
        
        # Refresh display
        self.fig.canvas.draw()
        
        # Print info to console
        print(f"📊 [{self.current_index}/{self.total_samples-1}] {base_name} - {len(annotations)} signals")
        if class_counts:
            signal_info = ", ".join([f"{name}: {count}" for name, count in class_counts.items()])
            print(f"   🎯 {signal_info}")
    
    def on_key_press(self, event):
        """Handle keyboard events for navigation"""
        if event.key == 'right' or event.key == 'n':
            # Next sample
            if self.current_index < self.total_samples - 1:
                self.current_index += 1
                self.update_display()
            else:
                print("📍 Already at last sample")
                
        elif event.key == 'left' or event.key == 'p':
            # Previous sample
            if self.current_index > 0:
                self.current_index -= 1
                self.update_display()
            else:
                print("📍 Already at first sample")
                
        elif event.key == 'r':
            # Toggle ROI visibility
            self.show_roi = not self.show_roi
            roi_status = "ON" if self.show_roi else "OFF"
            print(f"🎯 ROI display: {roi_status}")
            self.update_display()
            
        elif event.key == 'space':
            # Random sample (moved from 'r' key)
            new_index = random.randint(0, self.total_samples - 1)
            self.current_index = new_index
            print(f"🎲 Random sample: {self.current_index}")
            self.update_display()
            
        elif event.key == 'h':
            # Show help
            self.show_help()
            
        elif event.key == 's':
            # Save current visualization
            self.save_current()
            
        elif event.key == 't':
            # Switch to train set
            if self.dataset_split != 'train':
                self.dataset_split = 'train'
                self.current_index = 0
                self.load_dataset()
                self.update_display()
                print("✅ Switched to training set")
            
        elif event.key == 'v':
            # Switch to validation set
            if self.dataset_split != 'val':
                self.dataset_split = 'val'
                self.current_index = 0
                self.load_dataset()
                self.update_display()
                print("✅ Switched to validation set")
                
        elif event.key == 'home':
            # Go to first sample
            self.current_index = 0
            self.update_display()
            print("📍 First sample")
            
        elif event.key == 'end':
            # Go to last sample
            self.current_index = self.total_samples - 1
            self.update_display()
            print("📍 Last sample")
            
        elif event.key == 'q' or event.key == 'escape':
            # Quit
            print("👋 Goodbye!")
            plt.close('all')
    
    def show_help(self):
        """Display help information"""
        help_text = """
🎨 RF Spectrum YOLO Dataset Scrollable Visualizer
================================================

Navigation:
  ←/→ or P/N  : Previous/Next sample
  Home/End    : First/Last sample
  Space       : Random sample
  T           : Switch to training set
  V           : Switch to validation set

Display:
  R           : Toggle ROI visibility

Actions:
  S           : Save current visualization
  H           : Show this help
  Q/Esc       : Quit

Mouse:
  Scroll      : Zoom in/out
  Click+Drag  : Pan around image

Current Dataset: {dataset_path}
Current Split: {split} ({total} samples)
ROI Display: {roi_status}
Classes: {classes}
        """.format(
            dataset_path=self.dataset_path,
            split=self.dataset_split.upper(),
            total=self.total_samples,
            roi_status="ON" if self.show_roi else "OFF",
            classes=', '.join(self.class_names)
        )
        print(help_text)
    
    def save_current(self):
        """Save current visualization"""
        image_file = self.image_files[self.current_index]
        base_name = os.path.splitext(os.path.basename(image_file))[0]
        save_path = f"rf_spectrum_{self.dataset_split}_{base_name}.png"
        
        try:
            self.fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Saved visualization to: {save_path}")
        except Exception as e:
            print(f"❌ Error saving: {e}")
    
    def setup_matplotlib(self):
        """Setup matplotlib figure and interactions"""
        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(14, 8))
        self.fig.suptitle('RF Spectrum YOLO Dataset Browser', fontsize=16, fontweight='bold')
        
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Add instructions
        instructions = "Navigation: ←→/PN=Prev/Next | Space=Random | R=Toggle ROI | T/V=Train/Val | S=Save | H=Help | Q=Quit"
        self.fig.text(0.5, 0.95, instructions, ha='center', fontsize=10, 
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.8))
        
        # Make sure the window can receive keyboard focus
        self.fig.canvas.manager.set_window_title('RF Spectrum Browser - Click here and use arrow keys')
    
    def run(self):
        """Start the interactive visualization"""
        print("\n🎨 Starting RF Spectrum YOLO Dataset Browser...")
        print("📋 Controls:")
        print("   ←→ or P/N: Navigate samples")
        print("   Space: Random sample")
        print("   R: Toggle ROI visibility")
        print("   T/V: Switch train/val")
        print("   S: Save image")
        print("   H: Help")
        print("   Q: Quit")
        print("\n✨ Click on the plot window and use keyboard to navigate!")
        
        # Setup matplotlib
        self.setup_matplotlib()
        
        # Show initial sample
        self.update_display()
        
        # Show help initially
        self.show_help()
        
        # Start interactive mode
        plt.show()


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='Scrollable RF Spectrum YOLO Dataset Visualizer')
    parser.add_argument('--dataset', default='yolo_dataset', help='Path to YOLO dataset directory')
    parser.add_argument('--split', choices=['train', 'val'], default='train', help='Dataset split to visualize')
    parser.add_argument('--index', type=int, default=0, help='Starting sample index')
    
    args = parser.parse_args()
    
    try:
        # Create and run visualizer
        visualizer = ScrollableRFVisualizer(args.dataset, args.split)
        visualizer.current_index = min(args.index, visualizer.total_samples - 1)
        visualizer.run()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"Make sure the dataset exists at: {args.dataset}")


if __name__ == "__main__":
    main()
