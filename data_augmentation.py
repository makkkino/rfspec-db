#!/usr/bin/env python3

"""
RF Spectrum Data Augmentation Script
Generates augmented synthetic samples from existing 391 samples using various augmentation techniques
and stores them in a separate db_augmented directory
"""

import cv2
import numpy as np
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import random
from copy import deepcopy

class RFSpectrumAugmentor:
    def __init__(self, source_db_path="db", target_samples=1000):
        self.source_db_path = source_db_path
        self.target_samples = target_samples
        self.current_samples = 391
        
        self.source_images_path = os.path.join(source_db_path, "spectrum_histograms")
        self.source_annotations_path = os.path.join(source_db_path, "annotations") 
        self.source_noise_path = os.path.join(source_db_path, "noise_histograms")
        
        # Create augmented directories in separate root folder
        self.aug_root_path = "db_augmented"
        self.aug_images_path = os.path.join(self.aug_root_path, "spectrum_histograms")
        self.aug_annotations_path = os.path.join(self.aug_root_path, "annotations")
        self.aug_noise_path = os.path.join(self.aug_root_path, "noise_histograms")
        
        self.create_augmentation_dirs()
        
    def create_augmentation_dirs(self):
        """Create directories for augmented data"""
        dirs = [self.aug_images_path, self.aug_annotations_path, self.aug_noise_path]
        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {dir_path}")
    
    def add_noise(self, image, noise_level=0.005):
        """Add Gaussian noise to spectrum image - reduced noise to preserve weak signals"""
        # Use much lower noise level to preserve signal visibility
        noise = np.random.normal(0, noise_level * 255, image.shape).astype(np.uint8)
        noisy_image = cv2.add(image, noise)
        return noisy_image
    
    def adjust_brightness(self, image, factor=0.1):
        """Adjust brightness of spectrum"""
        factor = 1 + random.uniform(-factor, factor)
        bright_image = cv2.convertScaleAbs(image, alpha=factor, beta=0)
        return bright_image
    
    def frequency_shift(self, image, shift_pixels=None):
        """Simulate frequency shift by horizontal translation"""
        h, w = image.shape[:2]
        
        if shift_pixels is None:
            # Default shift range
            max_shift = min(10, w // 10)  # Don't shift more than 10% of width
            shift = random.randint(-max_shift, max_shift)
        else:
            # Use provided shift value
            shift = shift_pixels
        
        # Create transformation matrix
        M = np.float32([[1, 0, shift], [0, 1, 0]])
        shifted_image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_WRAP)
        
        return shifted_image, shift
    
    def time_stretch(self, image, stretch_factor=0.1):
        """Simulate time stretching by vertical scaling"""
        h, w = image.shape[:2]
        factor = 1 + random.uniform(-stretch_factor, stretch_factor)
        
        # Ensure minimum dimensions
        new_h = max(1, int(h * factor))
        resized = cv2.resize(image, (w, new_h))
        
        # Crop or pad to original size
        if new_h > h:
            start_y = (new_h - h) // 2
            result = resized[start_y:start_y + h, :]
        else:
            pad_y = (h - new_h) // 2
            result = cv2.copyMakeBorder(resized, pad_y, h - new_h - pad_y, 0, 0, cv2.BORDER_CONSTANT, value=0)
        
        return result, factor
    
    def power_scaling(self, image, scale_factor=0.1, min_factor=0.9):
        """Scale signal power - adaptive scaling based on signal strength"""
        # Limit power scaling to maintain signal integrity
        factor = 1 + random.uniform(-scale_factor, scale_factor)
        # Ensure factor doesn't go below specified minimum to preserve weak signals
        factor = max(min_factor, factor)
        scaled_image = cv2.convertScaleAbs(image, alpha=factor, beta=0)
        return scaled_image
    
    def update_bounding_boxes(self, annotation_file, h_shift=0, v_factor=1.0, new_img_shape=None):
        """Update bounding boxes after transformation and filter out tiny boxes"""
        tree = ET.parse(annotation_file)
        root = tree.getroot()
        
        # Get original image dimensions from XML
        size_elem = root.find('size')
        orig_img_width = int(size_elem.find('width').text)
        orig_img_height = int(size_elem.find('height').text)
        
        # Use new image shape if provided, otherwise use original
        if new_img_shape is not None:
            new_img_height, new_img_width = new_img_shape
            # Update XML size element
            size_elem.find('width').text = str(new_img_width)
            size_elem.find('height').text = str(new_img_height)
        else:
            new_img_width = orig_img_width
            new_img_height = orig_img_height
        
        # Keep track of objects to remove
        objects_to_remove = []
        
        # Update each bounding box
        for obj in root.findall('object'):
            bbox = obj.find('bndbox')
            
            # Get original coordinates
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            
            # Apply horizontal shift (frequency shift)
            xmin_new = max(0, min(new_img_width, xmin + h_shift))
            xmax_new = max(0, min(new_img_width, xmax + h_shift))
            
            # Apply vertical scaling (time stretch)
            y_center = (ymin + ymax) / 2
            y_height = ymax - ymin
            
            new_y_center = y_center * v_factor
            new_y_height = y_height * v_factor
            
            ymin_new = max(0, int(new_y_center - new_y_height / 2))
            ymax_new = min(new_img_height, int(new_y_center + new_y_height / 2))
            
            # Filter out tiny bounding boxes (likely noise artifacts)
            box_width = xmax_new - xmin_new
            box_height = ymax_new - ymin_new
            min_size = 5  # Minimum size in pixels
            
            if box_width < min_size or box_height < min_size:
                objects_to_remove.append(obj)
                continue
            
            # Update XML
            bbox.find('xmin').text = str(xmin_new)
            bbox.find('ymin').text = str(ymin_new)
            bbox.find('xmax').text = str(xmax_new)
            bbox.find('ymax').text = str(ymax_new)
        
        # Remove tiny bounding boxes
        for obj in objects_to_remove:
            root.remove(obj)
        
        return tree
    
    def assess_signal_strength(self, spectrum_img, noise_img):
        """Assess the signal strength to determine augmentation strategy"""
        signal_diff = spectrum_img.astype(float) - noise_img.astype(float)
        
        # Calculate signal-to-noise characteristics
        signal_power = np.percentile(signal_diff[signal_diff > 0], 95) if np.any(signal_diff > 0) else 1
        noise_power = np.std(noise_img)
        snr_estimate = 20 * np.log10(signal_power / (noise_power + 1e-10))
        
        # Classify signal strength
        if snr_estimate < 8:
            return "weak"
        elif snr_estimate < 15:
            return "medium"
        else:
            return "strong"
    
    def augment_sample(self, image_file, annotation_file, noise_file, output_id):
        """Apply random augmentations to a single sample with SNR-aware processing"""
        # Load images
        spectrum_img = cv2.imread(image_file, cv2.IMREAD_GRAYSCALE)
        noise_img = cv2.imread(noise_file, cv2.IMREAD_GRAYSCALE)
        
        # Assess signal strength to adapt augmentation strategy
        signal_strength = self.assess_signal_strength(spectrum_img, noise_img)
        
        # Apply random augmentations
        augmentations = []
        h_shift = 0
        v_factor = 1.0
        
        # 1. Frequency shift (70% chance)
        if random.random() < 0.7:
            spectrum_img, h_shift = self.frequency_shift(spectrum_img)
            noise_img, _ = self.frequency_shift(noise_img, h_shift)
            augmentations.append(f"freq_shift_{h_shift}")
        
        # 2. Time stretch (50% chance)
        if random.random() < 0.5:
            spectrum_img, v_factor = self.time_stretch(spectrum_img)
            # FIX: Apply same v_factor to noise image to maintain consistency
            noise_img, _ = self.time_stretch(noise_img, v_factor)
            augmentations.append(f"time_stretch_{v_factor:.2f}")
        
        # 3. Add noise (SNR-aware frequency)
        noise_prob = {"weak": 0.2, "medium": 0.4, "strong": 0.6}[signal_strength]
        if random.random() < noise_prob:
            # Use even lower noise for weak signals
            noise_level = {"weak": 0.002, "medium": 0.004, "strong": 0.005}[signal_strength]
            spectrum_img = self.add_noise(spectrum_img, noise_level)
            augmentations.append(f"noise_{signal_strength}")
        
        # 4. Brightness adjustment (60% chance)
        if random.random() < 0.6:
            spectrum_img = self.adjust_brightness(spectrum_img)
            augmentations.append("brightness")
        
        # 5. Power scaling (SNR-aware frequency and limits)
        power_prob = {"weak": 0.1, "medium": 0.2, "strong": 0.3}[signal_strength]
        if random.random() < power_prob:
            # More conservative scaling for weak signals
            scale_factors = {"weak": 0.05, "medium": 0.08, "strong": 0.1}
            min_factors = {"weak": 0.95, "medium": 0.92, "strong": 0.9}
            spectrum_img = self.power_scaling(spectrum_img, scale_factors[signal_strength], min_factors[signal_strength])
            augmentations.append(f"power_scale_{signal_strength}")
        
        # Save augmented images
        output_filename = f"{output_id:06d}"
        spectrum_output = os.path.join(self.aug_images_path, f"{output_filename}.png")
        noise_output = os.path.join(self.aug_noise_path, f"{output_filename}.png")
        
        cv2.imwrite(spectrum_output, spectrum_img)
        cv2.imwrite(noise_output, noise_img)
        
        # Update and save annotation with actual image shape
        updated_tree = self.update_bounding_boxes(annotation_file, h_shift, v_factor, spectrum_img.shape)
        
        # Update filename in annotation
        filename_elem = updated_tree.find('.//filename')
        if filename_elem is not None:
            filename_elem.text = f"{output_filename}.png"
        
        annotation_output = os.path.join(self.aug_annotations_path, f"{output_filename}.xml")
        updated_tree.write(annotation_output)
        
        return augmentations
    
    def generate_augmented_dataset(self):
        """Generate augmented dataset with only augmented samples"""
        samples_needed = self.target_samples
        
        print(f"Generating {samples_needed} augmented samples...")
        
        # Get list of original files
        original_files = []
        for i in range(1, self.current_samples + 1):
            filename = f"{i:06d}"
            image_file = os.path.join(self.source_images_path, f"{filename}.png")
            annotation_file = os.path.join(self.source_annotations_path, f"{filename}.xml")
            noise_file = os.path.join(self.source_noise_path, f"{filename}.png")
            
            if all(os.path.exists(f) for f in [image_file, annotation_file, noise_file]):
                original_files.append((image_file, annotation_file, noise_file))
        
        print(f"Found {len(original_files)} complete original samples to augment from")
        
        # Generate augmented samples only (no copying of originals)
        print("Generating augmented samples...")
        for i in range(samples_needed):
            # Randomly select a source sample
            source_files = random.choice(original_files)
            
            output_id = i + 1  # Start numbering from 1 for augmented samples
            
            augmentations = self.augment_sample(*source_files, output_id)
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{samples_needed} augmented samples")
        
        print(f"✅ Dataset augmentation completed!")
        print(f"📊 Total augmented samples: {samples_needed}")
        print(f"📁 Augmented data saved to: {self.aug_root_path}/")


def main():
    """Main function to run data augmentation"""
    print("🔬 RF Spectrum Data Augmentation")
    print("=" * 50)
    
    # Get target number of augmented samples
    try:
        target = int(input("Enter number of augmented samples to generate: ") or "1000")
    except ValueError:
        target = 1000
    
    if target <= 0:
        print("Target must be greater than 0!")
        return
    
    # Create augmentor
    augmentor = RFSpectrumAugmentor(target_samples=target)
    
    # Generate augmented dataset
    augmentor.generate_augmented_dataset()
    
    print("\n🎯 Next steps:")
    print("1. Update yolo_db.py to use db_augmented directory")
    print("2. Run: python3 yolo_db.py")
    print("3. Train your YOLO model with augmented data!")


if __name__ == "__main__":
    main()
