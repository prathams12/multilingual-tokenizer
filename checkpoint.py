import os 
import json
import tempfile
from pathlib import Path
from trying import Any

def save_checkpoint(checkpoint_path: Path, state: dict[str, Any]) -> None:
    
    """
    Saves collection progress using the atomic file replacement
    
    """

     