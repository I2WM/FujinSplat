"""Check the environment of FujinSplat: Python, PyTorch and CUDA, the Python packages, the two CUDA extensions of
3D Gaussian splatting, and the files that ship with the package. With --lpips, also build the LPIPS network of the
evaluation (this downloads the VGG-16 weights of torchvision on first use).

    python scripts/check_env.py [--lpips]
"""
import argparse
import importlib
import platform
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lpips", action="store_true", help="also build the LPIPS (VGG) network used by the evaluation")
    args = ap.parse_args()
    failed = []

    def report(name, good, detail=""):
        if not good:
            failed.append(name)
        print(f"[{'ok' if good else 'missing'}] {name}" + (f": {detail}" if detail else ""))

    report("Python", sys.version_info >= (3, 9), platform.python_version())
    try:
        import torch
        report("PyTorch", True, f"{torch.__version__}, built with CUDA {torch.version.cuda}")
        cuda = torch.cuda.is_available()
        report("CUDA device", cuda, torch.cuda.get_device_name(0) if cuda else "none visible; training, correction and reconstruction run on a GPU")
    except ImportError as e:
        report("PyTorch", False, str(e))
    for module in ("numpy", "scipy", "skimage", "lpips", "PIL", "plyfile"):
        try:
            report(module, True, getattr(importlib.import_module(module), "__version__", ""))
        except ImportError as e:
            report(module, False, str(e))
    try:
        from diff_gaussian_rasterization import GaussianRasterizationSettings
        recent = "antialiasing" in GaussianRasterizationSettings._fields
        report("diff_gaussian_rasterization", recent, "" if recent else
               "too old: the rasterizer of the reference implementation from October 2024 on is needed (antialiasing setting)")
    except ImportError as e:
        report("diff_gaussian_rasterization", False, str(e))
    try:
        from simple_knn._C import distCUDA2  # noqa: F401
        report("simple_knn", True)
    except ImportError as e:
        report("simple_knn", False, str(e))
    try:
        from fujinsplat import display, noise
        for path in (display.ASSET, noise.ASSET):
            report(f"fujinsplat/assets/{path.name}", path.is_file(), str(path))
    except ImportError as e:
        report("fujinsplat", False, f"{e}; install the package with `pip install -e .`")
    if args.lpips:
        try:
            import lpips
            lpips.LPIPS(net="vgg", verbose=False)
            report("LPIPS (VGG)", True)
        except Exception as e:  # download or weight errors
            report("LPIPS (VGG)", False, str(e))
    print("All checks passed." if not failed else "Failed: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
