"""Device management for GPU-aware inference."""
import logging
import torch

logger = logging.getLogger(__name__)


def get_device(preference: str = "auto") -> torch.device:
    """Get the best available device.
    
    Args:
        preference: 'auto', 'cpu', or 'cuda'
    
    Returns:
        torch.device
    """
    if preference == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            _log_gpu_info(device)
            return device
        logger.warning("CUDA requested but not available, falling back to CPU")
        return torch.device("cpu")
    
    if preference == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            _log_gpu_info(device)
            return device
        logger.info("CUDA not available, using CPU")
        return torch.device("cpu")
    
    return torch.device("cpu")


def get_available_vram() -> float:
    """Get available VRAM in GB. Returns 0 if no GPU."""
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
    total = total_bytes / (1024 ** 3)
    allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
    return max(0.0, total - allocated)


def has_sufficient_vram(required_gb: float = 1.2) -> bool:
    """Return True if CUDA is available and at least *required_gb* VRAM is free."""
    return get_available_vram() >= required_gb


def get_safe_batch_size(requested: int = 4, device=None) -> int:
    """Clamp inference batch size safely for 4 GB VRAM hardware constraints."""
    if device is not None and str(device).startswith("cuda"):
        avail = get_available_vram()
        if avail < 1.5:
            return 1
        if avail < 2.5:
            return min(requested, 2)
    return max(1, min(requested, 8))


def clear_gpu_memory():
    """Clear GPU memory cache."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        logger.debug("GPU memory cache cleared")


def _log_gpu_info(device):
    """Log GPU device information."""
    import torch
    props = torch.cuda.get_device_properties(device)
    total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
    total_gb = total_bytes / (1024 ** 3)
    logger.info(f"Using GPU: {props.name} ({total_gb:.1f} GB VRAM)")


class ModelManager:
    """Manages sequential model loading/unloading for limited VRAM."""
    
    def __init__(self, device: torch.device):
        self.device = device
        self._loaded_models: dict = {}
        self._model_order: list = []
    
    def register_model(self, name: str, loader_fn, unloader_fn=None):
        """Register a model with its loader and optional unloader."""
        self._loaded_models[name] = {
            'loader': loader_fn,
            'unloader': unloader_fn,
            'instance': None,
            'loaded': False
        }
    
    def get_model(self, name: str):
        """Get a model, loading it if necessary and unloading others first."""
        if name not in self._loaded_models:
            raise KeyError(f"Model '{name}' not registered")
        
        entry = self._loaded_models[name]
        if entry['loaded'] and entry['instance'] is not None:
            return entry['instance']
        
        # Unload other models first to free VRAM
        for other_name, other_entry in self._loaded_models.items():
            if other_name != name and other_entry['loaded']:
                self._unload_model(other_name)
        
        clear_gpu_memory()
        
        logger.info(f"Loading model: {name}")
        entry['instance'] = entry['loader']()
        entry['loaded'] = True
        return entry['instance']
    
    def _unload_model(self, name: str):
        """Unload a model from memory."""
        entry = self._loaded_models[name]
        if entry['unloader']:
            entry['unloader'](entry['instance'])
        entry['instance'] = None
        entry['loaded'] = False
        clear_gpu_memory()
        logger.info(f"Unloaded model: {name}")
    
    def unload_all(self):
        """Unload all models."""
        for name in list(self._loaded_models.keys()):
            if self._loaded_models[name]['loaded']:
                self._unload_model(name)
