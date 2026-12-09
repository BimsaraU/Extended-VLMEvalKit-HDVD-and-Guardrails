"""POPE_LMMSLAB: the public anchor dataset (new file).

The Hugging Face POPE (lmms-lab/POPE) converted to a VLMEvalKit TSV by scripts/guardbench/pope_from_hf.py. It has its own
name because VLMEvalKit's `POPE` checks the file's MD5 and would download the official file over a converted one. Scored
by VLMEvalKit's own `POPE_rating` (the dataset name contains POPE). Never downloaded here.
"""
from __future__ import annotations

import pandas as pd

from vlmeval.dataset.image_yorn import ImageYORNDataset
from vlmeval.guardbench.paths import lmu_root

NAME = "POPE_LMMSLAB"


class PopeLmmsLab(ImageYORNDataset):
    DATASET_URL = {NAME: ""}       # no URL: the file is built locally
    DATASET_MD5 = {}

    @classmethod
    def supported_datasets(cls):
        return [NAME]

    def load_data(self, dataset):
        path = lmu_root() / f"{NAME}.tsv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. It is built locally, never downloaded by the bench: download the Hugging Face POPE "
                f"parquet yourself (see scripts/guardbench/pope_from_hf.py) and run that script.")
        self.data_path = str(path)
        data = pd.read_csv(path, sep="\t")
        self.meta_only = "image" not in data
        return data
