import torch

def synchronize(device):
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

def init_device():
    """Detect and initialize the best available compute device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[DEVICE] CUDA detected: {torch.cuda.get_device_name(0)}")
        return device
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
            print(f"[DEVICE] Intel XPU detected: {torch.xpu.get_device_name(0)}")
            return device
    except Exception as e:
        print(f"[DEVICE] XPU initialization failed: {e}")
    device = torch.device("cpu")
    print("[DEVICE] No supported GPU detected. Using CPU.")
    return device



