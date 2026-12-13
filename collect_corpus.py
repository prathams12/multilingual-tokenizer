import argparse
import json
from datasets import load_dataset
from pathlib import Path
from dotenv import load_dotenv
import os
from checkpoint import save_checkpoint
from resumable_split import fill_split
from retry import retry_operation


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")



from config import (
    TOTAL_CHARS,
    VALID_CHARS_PER_LANG,
    SEED,
    SHUFFLE_BUFFER,
    OUT_DIR,
    LANGUAGES,
)

def make_quotas(total_chars):
    
    """
    Calculate the number of characters to collect for each language based on the total character count
    and the specified percentages in LANGUAGES.
    """

    quotas = {}
    for language, information in LANGUAGES.items():
        
        quotas[language] = int(total_chars * information[2] / 100)
    
    remaining_chars = total_chars - sum(quotas.values())
    if remaining_chars > 0:
        # Distribute remaining characters to the last language in the qoutas dictionary
        last_language = list(quotas.keys())[-1]
        quotas[last_language] += remaining_chars
    
    return quotas

def get_stream(dataset_name, configuration):
    
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    dataset = load_dataset(
        dataset_name,
        name=configuration,
        split="train",
        streaming=True,
        token=HF_TOKEN or None,
    )
    
    dataset = dataset.shuffle(
        buffer_size=SHUFFLE_BUFFER, 
        seed=SEED,
        max_buffer_input_shards=1
    
    )
    
    return dataset



def collect_language(
    dataset_name,
    configuration,
    train_path,
    valid_path,
    train_target,
    valid_target,
):
    """
    Collect training and validation data for one
    language with automatic interruption recovery.
    """

    def operation():

        dataset = get_stream(
            dataset_name,
            configuration,
        )

        source = iter(dataset)

        train_stats = fill_split(
            source,
            train_path,
            train_target,
        )

        valid_stats = fill_split(
            source,
            valid_path,
            valid_target,
        )

        return train_stats, valid_stats

    return retry_operation(operation)


def collect_all(total_chars, valid_chars_per_lang):
    
    quotas = make_quotas(total_chars)
    
    manifest = {
        
        "target_training_characters" : total_chars,
        "languages" : {}
    }
    
    for lang, information in LANGUAGES.items():
        
        dataset_name, configuration, percentage = information
        
        print(f"Collecting Language: {lang}")
        
        dataset = get_stream(dataset_name, configuration)
        
        source = iter(dataset)
        
        train_path = OUT_DIR / "train" / f"{lang}.jsonl"
        
        train_stats = fill_split(
            source, 
            train_path, 
            quotas[lang]
        )
        
        valid_path = OUT_DIR / "validation" / f"{lang}.jsonl"
        
        valid_stats = fill_split(
            source,
            valid_path,
            valid_chars_per_lang
        )
        
        manifest["languages"][lang] = {
            
            "dataset_name" : dataset_name,
            "configuration" : configuration,
            "percentage" : percentage,
            "train" : train_stats,
            "validation" : valid_stats
        }
        
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        
        with (OUT_DIR / "MANIFEST.json").open("w",encoding="utf-8") as file:
            json.dump(
                manifest, 
                file, 
                ensure_ascii=False, 
                indent=2
            )
        
        print(f"Corpus collection completed")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--total-chars",
        type=int,
        default=100_000
    )
    
    parser.add_argument(
        "--valid-chars",
        type=int,
        default=1_000
    )
    
    args = parser.parse_args()
    
    collect_all(args.total_chars, args.valid_chars)
    
            

    