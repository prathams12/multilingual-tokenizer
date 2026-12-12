import tempfile
import unittest
from pathlib import Path

from checkpoint import (
    
    save_checkpoint,
    load_checkpoint,
)


class TestCheckpoint(unittest.TestCase):
    
    def setUp(self):
        
        self.temp_dir = tempfile.TemporaryDirectory()
        
        self.path = (
            Path(self.temp_dir.name) / "checkpoint.json"
            
        )
        
        def tearDown(self):
            self.temp_dir.cleanup()
        
        def test_missing_checkpoint(self):
            
            self.assertIsNone(load_checkpoint(self.path))
            
        
        def test_save_and_load_checkpoint(self):
            
            state = {
                "language" : "ja",
                "split" : "train",
                "characters" : 5000,
                "documents" : 20
            }
                        