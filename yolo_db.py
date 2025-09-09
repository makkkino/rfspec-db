#!/usr/bin/env python3

'''
YOLO Dataset Generator for RF Spectrum Database
Converts VOC format annotations to YOLO format for radio frequency spectrum analysis
@author: Converted from Adam Olesiński's VOC implementation
'''

import xml.etree.ElementTree as ET
import os
import glob
import shutil
from pathlib import Path
import random

class YoloRFDB:
    def __init__(self, source_db_path, output_path='yolo_dataset', train_split=0.8, img_ext='png'):
        self.source_db_path = source_db_path
        self.output_path = output_path
        self.train_split = train_split
        self.img_ext = img_ext
        
        # Source paths - check for augmented directory structure
        if os.path.exists(os.path.join(source_db_path, 'annotations_aug')):
            # Augmented dataset structure
            self.source_annotations_path = os.path.join(source_db_path, 'annotations_aug')
            self.source_spectrum_images_path = os.path.join(source_db_path, 'spectrum_histograms_aug')
        else:
            # Regular dataset structure
            self.source_annotations_path = os.path.join(source_db_path, 'annotations')
            self.source_spectrum_images_path = os.path.join(source_db_path, 'spectrum_histograms')
        
        # Output YOLO dataset structure
        self.yolo_dataset_path = output_path
        self.images_train_path = os.path.join(output_path, 'images', 'train')
        self.images_val_path = os.path.join(output_path, 'images', 'val')
        self.labels_train_path = os.path.join(output_path, 'labels', 'train')
        self.labels_val_path = os.path.join(output_path, 'labels', 'val')
        
        # RF waveform classes mapping
        self.class_mapping = {
            'wv_am': 0,         # Amplitude Modulation
            'wv_fm': 1,         # Frequency Modulation
            'wv_wbfm': 1,       # Wideband FM (same as FM)
            'wv_cw': 2,         # Continuous Wave
            'wv_lsb': 3,        # Lower Side Band
            'wv_usb': 4,        # Upper Side Band
            'wv_ofdm': 5,       # Orthogonal Frequency Division Multiplexing
            'wv_dvbt_8kfft': 6  # Digital Video Broadcasting Terrestrial
        }
        
        self.class_names = ['am', 'fm', 'cw', 'lsb', 'usb', 'ofdm', 'dvbt']
        
        # Statistics
        self.total_images = 0
        self.train_count = 0
        self.val_count = 0
        self.class_counts = {name: 0 for name in self.class_names}
        
    def create_directory_structure(self):
        """Create YOLO dataset directory structure"""
        directories = [
            self.yolo_dataset_path,
            self.images_train_path,
            self.images_val_path,
            self.labels_train_path,
            self.labels_val_path
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {directory}")
    
    def parse_voc_annotation(self, xml_file_path):
        """Parse VOC XML annotation and extract bounding boxes and classes"""
        tree = ET.parse(xml_file_path)
        root = tree.getroot()
        
        # Get image dimensions
        size_elem = root.find('size')
        img_width = int(size_elem.find('width').text)
        img_height = int(size_elem.find('height').text)
        
        # Get filename
        filename = root.find('filename').text
        
        # Extract objects
        objects = []
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            
            # Skip unknown classes
            if class_name not in self.class_mapping:
                print(f"Warning: Unknown class '{class_name}' in {xml_file_path}")
                continue
                
            class_id = self.class_mapping[class_name]
            
            # Get bounding box
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            
            # Convert to YOLO format (center_x, center_y, width, height) normalized
            center_x = (xmin + xmax) / 2.0 / img_width
            center_y = (ymin + ymax) / 2.0 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height
            
            objects.append({
                'class_id': class_id,
                'class_name': class_name,
                'center_x': center_x,
                'center_y': center_y,
                'width': width,
                'height': height
            })
            
            # Update statistics
            self.class_counts[self.class_names[class_id]] += 1
        
        return {
            'filename': filename,
            'img_width': img_width,
            'img_height': img_height,
            'objects': objects
        }
    
    def write_yolo_annotation(self, annotation_data, output_file_path):
        """Write YOLO format annotation file"""
        with open(output_file_path, 'w') as f:
            for obj in annotation_data['objects']:
                line = f"{obj['class_id']} {obj['center_x']:.6f} {obj['center_y']:.6f} {obj['width']:.6f} {obj['height']:.6f}\n"
                f.write(line)
    
    def write_classes_file(self):
        """Write classes.txt file for YOLO"""
        classes_file_path = os.path.join(self.yolo_dataset_path, 'classes.txt')
        with open(classes_file_path, 'w') as f:
            for class_name in self.class_names:
                f.write(f"{class_name}\n")
        print(f"Created classes file: {classes_file_path}")
    
    def write_dataset_yaml(self):
        """Write dataset.yaml file for YOLO training"""
        yaml_content = f"""# RF Spectrum Dataset Configuration
path: {os.path.abspath(self.yolo_dataset_path)}
train: images/train
val: images/val

# Classes
nc: {len(self.class_names)}  # number of classes
names: {self.class_names}  # class names

# Dataset info
description: "Synthetic Radio Frequency Spectrum Snapshots Database for RFML"
authors: "Adam Olesiński"
version: "1.0"
"""
        
        yaml_file_path = os.path.join(self.yolo_dataset_path, 'dataset.yaml')
        with open(yaml_file_path, 'w') as f:
            f.write(yaml_content)
        print(f"Created dataset configuration: {yaml_file_path}")
    
    def get_image_files(self):
        """Get list of all image files and corresponding annotations"""
        annotation_files = sorted(glob.glob(os.path.join(self.source_annotations_path, '*.xml')))
        
        image_annotation_pairs = []
        for annotation_file in annotation_files:
            # Get corresponding image file
            base_name = os.path.splitext(os.path.basename(annotation_file))[0]
            image_file = os.path.join(self.source_spectrum_images_path, f"{base_name}.{self.img_ext}")
            
            if os.path.exists(image_file):
                image_annotation_pairs.append((image_file, annotation_file))
            else:
                print(f"Warning: Image file not found for annotation: {annotation_file}")
        
        return image_annotation_pairs
    
    def split_dataset(self, image_annotation_pairs):
        """Split dataset into train and validation sets"""
        random.shuffle(image_annotation_pairs)
        
        total_count = len(image_annotation_pairs)
        train_count = int(total_count * self.train_split)
        
        train_pairs = image_annotation_pairs[:train_count]
        val_pairs = image_annotation_pairs[train_count:]
        
        return train_pairs, val_pairs
    
    def copy_and_convert_files(self, file_pairs, images_dest_path, labels_dest_path, dataset_type):
        """Copy images and convert annotations for a dataset split"""
        count = 0
        for image_file, annotation_file in file_pairs:
            try:
                # Parse annotation
                annotation_data = self.parse_voc_annotation(annotation_file)
                
                # Generate new filename
                base_name = os.path.splitext(os.path.basename(image_file))[0]
                
                # Copy image
                dest_image_path = os.path.join(images_dest_path, f"{base_name}.{self.img_ext}")
                shutil.copy2(image_file, dest_image_path)
                
                # Write YOLO annotation
                dest_label_path = os.path.join(labels_dest_path, f"{base_name}.txt")
                self.write_yolo_annotation(annotation_data, dest_label_path)
                
                count += 1
                
            except Exception as e:
                print(f"Error processing {image_file}: {str(e)}")
                continue
        
        print(f"Processed {count} files for {dataset_type} set")
        return count
    
    def generate_statistics_report(self):
        """Generate and save dataset statistics"""
        report = f"""# RF Spectrum YOLO Dataset Statistics

## Dataset Overview
- Total images: {self.total_images}
- Training images: {self.train_count}
- Validation images: {self.val_count}
- Train/Val split: {self.train_split:.1%} / {1-self.train_split:.1%}

## Class Distribution
"""
        
        total_objects = sum(self.class_counts.values())
        for i, class_name in enumerate(self.class_names):
            count = self.class_counts[class_name]
            percentage = (count / total_objects * 100) if total_objects > 0 else 0
            report += f"- Class {i} ({class_name}): {count} objects ({percentage:.1f}%)\n"
        
        report += f"\nTotal objects: {total_objects}\n"
        
        # Add RF waveform descriptions
        report += """
## RF Waveform Classes Description
- AM (Amplitude Modulation): Signal amplitude varies with modulating signal
- FM (Frequency Modulation): Signal frequency varies with modulating signal  
- CW (Continuous Wave): Unmodulated carrier wave
- LSB (Lower Side Band): Lower sideband of SSB modulation
- USB (Upper Side Band): Upper sideband of SSB modulation
- OFDM (Orthogonal Frequency Division Multiplexing): Multi-carrier modulation
- DVBT (Digital Video Broadcasting Terrestrial): Digital TV broadcasting standard
"""
        
        stats_file_path = os.path.join(self.yolo_dataset_path, 'dataset_statistics.md')
        with open(stats_file_path, 'w') as f:
            f.write(report)
        
        print(f"Dataset statistics saved to: {stats_file_path}")
        print(report)
    
    def convert_dataset(self):
        """Main method to convert VOC dataset to YOLO format"""
        print("Starting RF Spectrum dataset conversion to YOLO format...")
        
        # Create directory structure
        self.create_directory_structure()
        
        # Get all image-annotation pairs
        image_annotation_pairs = self.get_image_files()
        self.total_images = len(image_annotation_pairs)
        
        if self.total_images == 0:
            print("Error: No valid image-annotation pairs found!")
            return False
        
        print(f"Found {self.total_images} image-annotation pairs")
        
        # Split dataset
        train_pairs, val_pairs = self.split_dataset(image_annotation_pairs)
        
        # Process training set
        print("\nProcessing training set...")
        self.train_count = self.copy_and_convert_files(
            train_pairs, self.images_train_path, self.labels_train_path, "training"
        )
        
        # Process validation set
        print("\nProcessing validation set...")
        self.val_count = self.copy_and_convert_files(
            val_pairs, self.images_val_path, self.labels_val_path, "validation"
        )
        
        # Create auxiliary files
        self.write_classes_file()
        self.write_dataset_yaml()
        self.generate_statistics_report()
        
        print(f"\n✅ Dataset conversion completed successfully!")
        print(f"YOLO dataset created at: {os.path.abspath(self.yolo_dataset_path)}")
        
        return True


def main():
    """Example usage of YoloRFDB converter"""
    # Configuration - can use original db or augmented/synthetic data
    import sys
    
    if len(sys.argv) > 1:
        source_db_path = sys.argv[1]
    else:
        source_db_path = "db"  # Path to existing VOC format database
        
    output_path = "yolo_dataset_"+source_db_path # Output path for YOLO dataset
    train_split = 0.8  # 80% for training, 20% for validation
    
    # Create converter instance
    converter = YoloRFDB(
        source_db_path=source_db_path,
        output_path=output_path,
        train_split=train_split,
        img_ext='png'
    )
    
    # Convert dataset
    success = converter.convert_dataset()
    
    if success:
        print("\n🎯 Ready to train YOLO models!")
        print("📁 Dataset structure:")
        print(f"   {output_path}/")
        print("   ├── images/")
        print("   │   ├── train/")
        print("   │   └── val/")
        print("   ├── labels/")
        print("   │   ├── train/")
        print("   │   └── val/")
        print("   ├── dataset.yaml")
        print("   ├── classes.txt")
        print("   └── dataset_statistics.md")


if __name__ == "__main__":
    main()
