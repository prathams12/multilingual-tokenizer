import json 
import os
from pathlib import Path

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
    
    checkpoint_path = output_path.with_suffix(".checkpoint.json")
    
    state = load_checkpoint(checkpoint_path)
    
    if state is None :
        
        if output_path.exists():
            raise RuntimeError(
                "Output Exists without a checkpoint"
                "use a new output path"
            )
        
        
        state = {
            
            "character": 0,
            "document": 0,
            "rows_consumed": 0,
            "file_offset": 0,
            "target_chars": target_chars,
            "completed": False,
        }
        
        save_checkpoint(checkpoint_path, state)
        
        if state["target_chars"] != target_chars:
            
            raise RuntimeError(
                "checkpoint target does not match"
                "the requested collection target")
            
        
        if output_path.exists():
            
            if output_path.stat().st_size > 0:
                
                raise RuntimeError(
                    "Corpus file is smaller than"
                    "the commited checkpoint offset"
                )
            
            mode = "r+b"
            
        else:
            
            if state["file_offset"] != 0:
                
                raise RuntimeError(
                    "Committed corpus file is missing"
                )
        
            mode = "w+b"
        
        source = iter(source)
        
        with output_path.open(mode) as file:
            
            # Remove any uncommitted data
            
            file.seek(state["file_offset"])
            file.truncate()
            
            # Replay previously consumed dataset rows
            
            for _ in range(state["rows_consumed"]):
                
                try:
                    next(source)
                
                except StopIteration as error:
                    raise RuntimeError(
                        "Dataset exhausted during recovery"
                    ) from error
                
            
            if state["completed"]:
                
                return {
                    "characters" : state["characters"],
                    "documents" : state["documents"]
                }
            
            while state["characters"] < target_chars:
                
                try:
                    row = next(source)
                    
                except StopIteration as error:
                    commit_progress(file, checkpoint_path, state)
                    
                    raise RuntimeError(
                        "Dataset exhausted before "
                        "reaching the target"
                    ) from error
                
                state["rows_consumed"] += 1
                
                text = row.get("text")
                
                if isinstance(text, str) and text.strip():
                    
                    try:
                        text.encode("utf-8")
                    
                    except UnicodeEncodeError:
                        pass
                    
                    else:
                        
                        remaining = (target_chars - state["characters"])
                        
                        selected_text = text[:remaining]
                        
                        record = {"text": selected_text}
                        
                        payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                        
                        file.write(payload)
                        
                        state["characters"] += len(selected_text)
                        
                        state["documents"] += 1
                        
                        if (state["rows_consumed"] % checkpoint_interval) == 0:
                            
                            commit_progress(file, checkpoint_path, state)
                            
                            print(
                                f"{output_path.name}: "
                                f"{state["characters"]:,}/"
                                f"{target_chars:,} characters"
                            )
                        
            state["completed"] = True
            
            commit_progress(file, checkpoint_path, state)
            
            return {
                "characters": state["characters"],
                "documents": state["documents"]
            }
    
    
    