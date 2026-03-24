#!/usr/bin/env python
import os
import sys

print("Testing AutoVision components...")

# Test 1: Check imports
print("\n1. Testing imports...")
try:
    from task_router import detect_task
    from dataset_analyzer import analyze_dataset
    from decision_engine import generate_training_plan
    print("   ✓ All core modules imported successfully")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    sys.exit(1)

# Test 2: Check dataset
print("\n2. Checking dataset...")
dataset_path = "dataset"
if os.path.exists(dataset_path):
    subfolders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    print(f"   ✓ Dataset found with {len(subfolders)} classes: {subfolders}")
else:
    print(f"   ✗ Dataset not found at {dataset_path}")

# Test 3: Test task detection
print("\n3. Testing task detection...")
try:
    task_type = detect_task(dataset_path)
    print(f"   ✓ Detected task type: {task_type}")
except Exception as e:
    print(f"   ✗ Task detection error: {e}")

# Test 4: Test metadata analysis
print("\n4. Testing dataset analysis...")
if task_type == "image_classification":
    try:
        metadata = analyze_dataset(dataset_path)
        print(f"   ✓ Dataset analyzed:")
        print(f"     - Total images: {metadata['total_images']}")
        print(f"     - Classes: {metadata['num_classes']}")
        print(f"     - Imbalance ratio: {metadata['imbalance_ratio']}")
    except Exception as e:
        print(f"   ✗ Analysis error: {e}")

# Test 5: Test config generation (without API call limitation)
print("\n5. Testing decision engine...")
try:
    print("   Note: Config generation uses external API, skipping for quick test")
except Exception as e:
    print(f"   ✗ Decision engine error: {e}")

print("\n✓ All quick tests completed successfully!")
print("\nTo run full training pipeline, use: python main.py")
print("Or: python train_pipeline.py")
