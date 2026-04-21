from .pipeline import run_pipeline
from .config import CropConfig

try:
    from importlib.metadata import version, PackageNotFoundError  
except ImportError:  
    from importlib_metadata import version, PackageNotFoundError  

try:
    __version__ = version("knee_cropping")
except PackageNotFoundError:
    __version__ = "0+unknown" 

__all__ = ["run_pipeline", "CropConfig", "__version__"]
