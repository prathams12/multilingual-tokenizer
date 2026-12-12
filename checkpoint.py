import os 
import json
import tempfile
from pathlib import Path
from typing import Any

def save_checkpoint(checkpoint_path: Path, state: dict[str, Any]) -> None:
    
    """
    Saves collection progress using the atomic file replacement
    
    """
    
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    temp_path = None
    
    try: 
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_path.parent,
            prefix="checkpoint_",
            suffix=".tmp",
            delete=False,
        ) as file :
            
            temp_path = Path(file.name)
            
            json.dump(state, file, ensure_ascii=False, indent=2)
            
            file.flush()
            os.fsync(file.fileno())
            
        os.replace(temp_path, checkpoint_path)
        
    finally:
        if temp_path is not None :
            temp_path.unlink(missing_ok=True)

def load_checkpoint(checkpoint_path: Path,) -> dict[str, Any] | None:
    
    """ 
    Load previously saved collection progress.
    
    Return None if the checkpoint file does not exist.
    
    """
    
    if not checkpoint_path.exists():
        return None
    
    with checkpoint_path.open("r", encoding="utf-8") as file:
        state = json.load(file)
    
    if not isinstance(state, dict):
        raise ValueError(f"Invalid Checkpoint format : {checkpoint_path}")
    
    
    return state
    