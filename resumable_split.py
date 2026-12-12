import json 
import os
import pathlib as Path

from checkpoint import save_checkpoint, load_checkpoint
from config import CHECKPOINT_INTERVAL

def commit_progress(file, checkpoint_path, state):
    
    """"
    Persist corpus data before commiting its checkpoint
    
    """
    
    file.flush()
    os.fsync(file.fileno())
    
    state["file_offset"] = file.tell()
    
    save_checkpoint(checkpoint_path, state)
    


def fill_split(source, output_path, target_chars, checkpoint_interval=CHECKPOINT_INTERVAL):
    
    """"
    collect a corpus split with interruption recovery
    
    Source must start at the beginning of this split
    
    """
    
    
    if target_chars <= 0 or checkpoint_interval <= 0:
        raise ValueError("Invalid Collection Configuration")
    
    output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = 