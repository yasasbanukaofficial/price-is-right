"""Reusable parallel dataset loader modeled on ed-donner/llm_engineering week6/pricer/loaders.py."""

import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Iterator, List

from datasets import Dataset, load_dataset
from tqdm.auto import tqdm

from price_prediction.schema import Item

CHUNK_SIZE = 1000
WORKERS = max((os.cpu_count() or 2) - 1, 1)


class ItemLoader:
    """Load and parse Amazon Reviews 2023 category metadata into ``Item`` objects in parallel."""

    def __init__(
        self,
        category: str,
        min_price: float = 0.0,
        max_price: float = 5000.0,
        min_chars: int = 0,
    ) -> None:
        self.category = category
        self.min_price = min_price
        self.max_price = max_price
        self.min_chars = min_chars
        self.dataset: Dataset | None = None

    def from_datapoint(self, datapoint: dict) -> Item | None:
        return Item.parse(
            datapoint,
            category=self.category,
            min_price=self.min_price,
            max_price=self.max_price,
            min_chars=self.min_chars,
        )

    def from_chunk(self, chunk: Dataset) -> List[Item]:
        return [item for dp in chunk if (item := self.from_datapoint(dp)) is not None]

    def chunk_generator(self) -> Iterator[Dataset]:
        assert self.dataset is not None, "Call load() before iterating chunks."
        size = len(self.dataset)
        for i in range(0, size, CHUNK_SIZE):
            yield self.dataset.select(range(i, min(i + CHUNK_SIZE, size)))

    def load_in_parallel(self, workers: int = WORKERS) -> List[Item]:
        assert self.dataset is not None, "Call load() before loading in parallel."
        results: List[Item] = []
        chunk_count = (len(self.dataset) + CHUNK_SIZE - 1) // CHUNK_SIZE
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in tqdm(pool.map(self.from_chunk, self.chunk_generator()), total=chunk_count):
                results.extend(batch)
        return results

    def load(self, workers: int = WORKERS) -> List[Item]:
        start = datetime.now()
        self.dataset = load_dataset(
            "McAuley-Lab/Amazon-Reviews-2023",
            f"raw_meta_{self.category}",
            split="full",
            trust_remote_code=True,
        )
        results = self.load_in_parallel(workers)
        elapsed = (datetime.now() - start).total_seconds() / 60
        print(f"Completed {self.category}: {len(results):,} items in {elapsed:.1f} mins", flush=True)
        return results
