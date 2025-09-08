#!/usr/bin/env python3
"""
Setup script for AI Recipe Finder RAG Pipeline
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and print the result."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"   stdout: {e.stdout}")
        if e.stderr:
            print(f"   stderr: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is suitable."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor} is too old. Please use Python 3.8+")
        return False

def check_csv_file():
    """Check if the CSV file exists."""
    print("📄 Checking for recipe data...")
    if os.path.exists("13k-recipes.csv"):
        file_size = os.path.getsize("13k-recipes.csv") / (1024 * 1024)  # MB
        print(f"✅ Found 13k-recipes.csv ({file_size:.1f} MB)")
        return True
    else:
        print("❌ 13k-recipes.csv not found in current directory")
        print("   Please ensure the CSV file is in the same directory as this script")
        return False

def install_dependencies():
    """Install required dependencies."""
    return run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing dependencies"
    )

def run_tests():
    """Run the test suite."""
    print("\n🧪 Running tests...")
    return run_command(
        f"{sys.executable} test_rag.py",
        "Running RAG pipeline tests"
    )

def main():
    """Main setup function."""
    print("🍳 AI Recipe Finder - Setup Script")
    print("=" * 40)
    
    # Check prerequisites
    checks = [
        check_python_version(),
        check_csv_file()
    ]
    
    if not all(checks):
        print("\n❌ Prerequisites not met. Please fix the issues above.")
        return
    
    print("\n📦 Installing dependencies...")
    if not install_dependencies():
        print("\n❌ Dependency installation failed.")
        print("Try manually running: pip install -r requirements.txt")
        return
    
    # Ask if user wants to run tests
    while True:
        run_test = input("\n🧪 Would you like to run tests? (y/n): ").lower().strip()
        if run_test in ['y', 'yes']:
            run_tests()
            break
        elif run_test in ['n', 'no']:
            print("⏭️  Skipping tests")
            break
        else:
            print("   Please enter 'y' or 'n'")
    
    print("\n🎉 Setup complete!")
    print("\n🚀 Quick Start:")
    print("   1. To start the interactive recipe finder:")
    print("      python rag_recipe_finder.py")
    print("   2. To run tests:")
    print("      python test_rag.py")
    print("   3. Optional: Set OpenAI API key for enhanced responses:")
    print("      export OPENAI_API_KEY='your-api-key-here'")
    print("\n📚 For more information, see README.md")

if __name__ == "__main__":
    main() 