#!/usr/bin/env python
"""
System status checks.

This file was previously broken (syntax/indentation errors, undefined variables).
It is not part of the core pipeline but should remain runnable for developers.
"""

import os
import sys

def check_python_env():
    print("\nChecking Python Environment...")
    print(f"   Python: {sys.executable}")
    print(f"   Version: {sys.version.split()[0]}")
    
    # Check for venv
    if ".venv" in sys.executable or "venv" in sys.executable:
        print("   ✓ Using virtual environment")
        return True
    else:
        print("   ⚠ Not using virtual environment (consider activating .venv)")
        return True

def check_dependencies():
    print("\nChecking Dependencies...")
    required = {
        'numpy': '< 2',
        'tensorflow': '>= 2.10',
        'pandas': '',
        'sklearn': '',
        'joblib': '',
        'PIL': 'pillow',
        'requests': '',
        'dotenv': 'python-dotenv',
        'ultralytics': '',
        'fastapi': ''
    }
    
    missing = []
    for module, display_name in required.items():
        try:
            __import__(module)
            print(f"   ✓ {display_name or module}")
        except ImportError:
            missing.append(display_name or module)
            print(f"   ✗ {display_name or module}")
    
    if missing:
        print(f"\n   Missing packages: {', '.join(missing)}")
        print(f"   Install with: pip install {' '.join(missing)}")
        return False
    return True

def check_dataset():
    print("\nChecking Dataset...")
    dataset_path = "dataset"
    
    if not os.path.exists(dataset_path):
        print(f"   ✗ Dataset not found at {dataset_path}")
        return False
    
    classes = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    if not classes:
        print(f"   ✗ No class folders found in {dataset_path}")
        return False

    total_images = 0
    for cls in classes:
        cls_dir = os.path.join(dataset_path, cls)
        images = [
            f
            for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"))
        ]
        total_images += len(images)
        print(f"   ✓ {cls}: {len(images)} images")

    print(f"   ✓ Total: {total_images} images in {len(classes)} classes")
    return total_images > 0

def check_config():
    print("\nChecking Configuration...")
    
    if os.path.exists(".env"):
        print("   ✓ .env file found")
        try:
            content = open(".env", "r", encoding="utf-8").read()
        except Exception:
            content = ""
        if "OPENROUTER_API_KEY" in content:
            print("   ✓ OPENROUTER_API_KEY configured")
        else:
            print("   ⚠ OPENROUTER_API_KEY not found in .env")
    else:
        print("   ⚠ .env file not found")
    
    return True

def check_directories():
    print("\nChecking Directories...")
    
    required_dirs = ["experiments", "registry", "dataset"]
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"   ✓ {dir_name}/")
        else:
            try:
                os.makedirs(dir_name, exist_ok=True)
                print(f"   ✓ {dir_name}/ (created)")
            except Exception as e:
                print(f"   ✗ {dir_name}/ - {e}")
                return False
    
    return True

def check_imports():
    print("\nChecking Module Imports...")
    
    modules = [
        "task_router",
        "dataset_analyzer",
        "decision_engine",
        "trainers.image_trainer",
        "trainers.tabular_trainer",
        "trainers.nlp_trainer",
        "trainers.detection_trainer"
    ]
    
    for module in modules:
        try:
            __import__(module)
            print(f"   ✓ {module}")
        except ImportError as e:
            print(f"   ✗ {module} - {e}")
            return False
    
    return True

def main():
    print("\n" + "="*50)
    print("AutoVision System Status Check")
    print("="*50)
    
    checks = [
        ("Python Environment", check_python_env),
        ("Dependencies", check_dependencies),
        ("Dataset", check_dataset),
        ("Configuration", check_config),
        ("Directories", check_directories),
        ("Module Imports", check_imports),
    ]
    
    results = []
    for check_name, check_func in checks:
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            print(f"\n   ✗ Error during check: {e}")
            results.append((check_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for check_name, result in results:
        status = "✓" if result else "✗"
        print(f"{status} {check_name}")
    
    print(f"\n{passed}/{total} checks passed")
    
    if passed == total:
        print("\n✓ System is ready to train!")
        print("\nTo start training, run:")
        print("   python main.py")
        print("   or")
        print("   python train_pipeline.py")
        return 0
    else:
        print("\n✗ Some checks failed. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
