"""
Verify Setup

Check that all components are properly installed and configured.
"""

import os
import sys
from pathlib import Path


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        return False, f"Python 3.9+ required, got {version.major}.{version.minor}"
    return True, f"Python {version.major}.{version.minor}.{version.micro}"


def check_dependencies():
    """Check required dependencies"""
    required = [
        ('groq', 'groq'),
        ('sentence_transformers', 'sentence-transformers'),
        ('chromadb', 'chromadb'),
        ('numpy', 'numpy'),
        ('dotenv', 'python-dotenv'),
    ]
    
    results = []
    for module_name, package_name in required:
        try:
            __import__(module_name)
            results.append((package_name, True, "OK"))
        except ImportError as e:
            results.append((package_name, False, str(e)))
    
    return results


def check_env_vars():
    """Check required environment variables"""
    from dotenv import load_dotenv
    load_dotenv()
    
    env_vars = [
        ('GROQ_API_KEY', 'Required for Groq (free tier)', True),
        ('GOOGLE_API_KEY', 'Optional for Gemini', False),
        ('OPENAI_API_KEY', 'Optional for GPT-4 judge', False),
    ]
    
    results = []
    for var, description, required in env_vars:
        value = os.getenv(var)
        if value:
            masked = value[:4] + '...' + value[-4:] if len(value) > 8 else '***'
            results.append((var, True, masked))
        else:
            status = "Not set" if not required else "REQUIRED - Not set"
            results.append((var, not required, status))
    
    return results


def check_data_files():
    """Check data files exist"""
    project_root = Path(__file__).parent.parent
    
    required_files = [
        'data/debugging/bugs.json',
        'data/customer_support/tickets.json',
        'data/research/ground_truth_facts.json',
    ]
    
    results = []
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            size = full_path.stat().st_size
            results.append((file_path, True, f"{size} bytes"))
        else:
            results.append((file_path, False, "Not found"))
    
    return results


def check_package_imports():
    """Check package imports work"""
    imports = [
        ('src.architectures', 'SharedRAG, NamespacedRAG, UnifiedCompression, FederatedCompression'),
        ('src.scenarios', 'DebuggingScenario, CustomerSupportScenario, ResearchScenario'),
        ('src.metrics', 'calculate_all_metrics'),
        ('src.agents', 'BaseAgent, DebuggingAgent'),
        ('src.utils', 'GroqClient, LocalEmbeddingFunction'),
    ]
    
    # Add project root to path
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    results = []
    for module, components in imports:
        try:
            exec(f"from {module} import {components}")
            results.append((module, True, components))
        except Exception as e:
            results.append((module, False, str(e)[:50]))
    
    return results


def print_section(title: str, results: list, success_col: str = "Status"):
    """Print a formatted section"""
    print(f"\n{title}")
    print("-" * 60)
    
    for item in results:
        name, success, info = item
        status = "✓" if success else "✗"
        color_start = "\033[92m" if success else "\033[91m"
        color_end = "\033[0m"
        print(f"  {color_start}{status}{color_end} {name}: {info}")


def main():
    print("\n" + "="*60)
    print("SETUP VERIFICATION")
    print("="*60)
    
    all_passed = True
    
    # Python version
    py_ok, py_info = check_python_version()
    print(f"\nPython: {'✓' if py_ok else '✗'} {py_info}")
    all_passed = all_passed and py_ok
    
    # Dependencies
    dep_results = check_dependencies()
    print_section("Dependencies", dep_results)
    all_passed = all_passed and all(r[1] for r in dep_results)
    
    # Environment variables
    env_results = check_env_vars()
    print_section("Environment Variables", env_results)
    # Only GOOGLE_API_KEY is required
    google_key_ok = any(r[0] == 'GOOGLE_API_KEY' and r[1] for r in env_results)
    all_passed = all_passed and google_key_ok
    
    # Data files
    data_results = check_data_files()
    print_section("Data Files", data_results)
    all_passed = all_passed and all(r[1] for r in data_results)
    
    # Package imports
    import_results = check_package_imports()
    print_section("Package Imports", import_results)
    all_passed = all_passed and all(r[1] for r in import_results)
    
    # Summary
    print("\n" + "="*60)
    if all_passed:
        print("✓ All checks passed! Ready to run experiments.")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
    print("="*60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
