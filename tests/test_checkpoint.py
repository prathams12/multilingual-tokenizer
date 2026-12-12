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
    
        save_checkpoint(self.path, state)
        
        self.assertEqual(load_checkpoint(self.path), state,)
        
    
    def test_overwrite_checkpoint(self):
        
        save_checkpoint(
            
            self.path,
            {"characters": 1000},
        )
        
        save_checkpoint(
            
            self.path,
            {"characters": 2000},
        )
        
        self.assertEqual(
            
            load_checkpoint(self.path),
            {"characters": 2000},
        )
        
    
    def test_unicode_checkpoint(self):
        
        state = {
            
            "text" : "日本語 English हिन्दी 中文"
            
        }
        
        save_checkpoint(self.path, state)
        
        self.assertEqual(load_checkpoint(self.path), state)
        
    
    def test_invalid_checkpoint(self):
        
        self.path.write_text(
            "[]",
            encoding="utf-8",
        )
        
        with self.assertRaises(ValueError):
            load_checkpoint(self.path)

if __name__ == "__main__":
    unittest.main()
