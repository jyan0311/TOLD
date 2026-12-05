"""SPIN-specific dataset that loads both prompt and ground-truth response.

Unlike RLHFDataset which only returns raw_prompt for rollout, this dataset
also returns the ground-truth response text so that the SPIN trainer can
construct chosen (= SFT ground truth) and rejected (= model generated) pairs.

Expected parquet schema:
  - `prompt_key` column: chat-style messages or plain text prompt
  - `response_key` column: ground-truth response text (the "real" answer)

The ground-truth response is stored as a non-tensor field (`ground_truth`)
so that the trainer can tokenize it later with the same chat template used
by the rollout engine.
"""

import copy
import os

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset

logger = __import__("logging").getLogger(__name__)


class SPINDataset(Dataset):
    """Dataset for SPIN training that provides prompts and ground-truth responses.

    Inherits the prompt-loading logic from RLHFDataset but additionally
    extracts a ground-truth response field for constructing the "real"
    (chosen) side of the SPIN pair.
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer,
        config: DictConfig,
        processor=None,
        max_samples: int = -1,
    ):
        if not isinstance(data_files, list | ListConfig):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.response_key = config.get("response_key", "response")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})
        self.use_shm = config.get("use_shm", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")

        self._download()
        self._read_files_and_tokenize()

    # ------------------------------------------------------------------
    # File I/O (same pattern as RLHFDataset)
    # ------------------------------------------------------------------

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir, use_shm=self.use_shm)

    def _read_files_and_tokenize(self):
        import datasets as hf_datasets

        dataframes = []
        for parquet_file in self.data_files:
            if parquet_file.endswith(".parquet"):
                dataframe = hf_datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif parquet_file.endswith(".json") or parquet_file.endswith(".jsonl"):
                dataframe = hf_datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise ValueError(f"Unsupported file format: {parquet_file}")
            dataframes.append(dataframe)
        self.dataframe: hf_datasets.Dataset = hf_datasets.concatenate_datasets(dataframes)

        total = len(self.dataframe)
        print(f"[SPINDataset] total samples: {total}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rng = np.random.default_rng(self.seed)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.select(indices.tolist())
            print(f"[SPINDataset] selected {self.max_samples} samples out of {total}")

        self.dataframe = self._maybe_filter_out_long_prompts(self.dataframe)

    def _maybe_filter_out_long_prompts(self, dataframe):
        if not self.filter_overlong_prompts:
            return dataframe

        tokenizer = self.tokenizer
        prompt_key = self.prompt_key
        num_workers = self.config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        num_workers = min(num_workers, os.cpu_count()) if num_workers is not None else None

        if self.processor is not None:
            def doc2len(doc) -> int:
                try:
                    messages = self._build_messages(doc, key=prompt_key)
                    text = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
                    )
                    return len(
                        self.processor.tokenizer(
                            text=text, add_special_tokens=False, return_attention_mask=False
                        )["input_ids"]
                    )
                except Exception:
                    return self.max_prompt_length + 1
        else:
            def doc2len(doc) -> int:
                try:
                    messages = self._build_messages(doc, key=prompt_key)
                    text = tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
                    )
                    return len(tokenizer(text)["input_ids"])
                except Exception:
                    return self.max_prompt_length + 1

        dataset_len = len(dataframe)
        dataframe = dataframe.filter(
            lambda doc: doc2len(doc) <= self.max_prompt_length,
            num_proc=num_workers,
            desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
        )
        if len(dataframe) < dataset_len:
            print(f"[SPINDataset] Filtered {dataset_len - len(dataframe)}/{dataset_len} overlong prompts")
        return dataframe

    # ------------------------------------------------------------------
    # Message building
    # ------------------------------------------------------------------

    def _build_messages(self, row_dict, key=None):
        """Build chat messages from a row dict, same logic as RLHFDataset."""
        if key is None:
            key = self.prompt_key
        prompt = row_dict.get(key, None)
        if prompt is None:
            raise ValueError(f"Key '{key}' not found in row: {list(row_dict.keys())}")

        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list):
            messages = prompt
        else:
            raise TypeError(f"Unexpected type for key '{key}': {type(prompt)}")
        return messages

    def _extract_ground_truth(self, row_dict):
        """Extract ground-truth response text from the row.

        Supports:
        - Plain string: "The answer is 42"
        - List of messages: [{"role": "assistant", "content": "The answer is 42"}]
        """
        gt = row_dict.get(self.response_key, None)
        if gt is None:
            return ""
        if isinstance(gt, str):
            return gt
        if isinstance(gt, list):
            # Extract assistant content from message list
            for msg in reversed(gt):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return msg.get("content", "")
            # Fallback: concatenate all content
            return " ".join(m.get("content", "") for m in gt if isinstance(m, dict))
        return str(gt)

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    def __getitem__(self, item):
        row_dict: dict = self.dataframe[item]
        row_dict["raw_prompt"] = self._build_messages(row_dict, key=self.prompt_key)
        row_dict["ground_truth"] = self._extract_ground_truth(row_dict)

        # Remove large fields that are not needed
        row_dict.pop(self.image_key, None)
        row_dict.pop(self.video_key, None)

        # Dummy tensor so DataProto.batch is not empty
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        # Add index
        if "extra_info" not in row_dict or row_dict["extra_info"] is None:
            row_dict["extra_info"] = dict()
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs

        return row_dict

    def __len__(self):
        return len(self.dataframe)
