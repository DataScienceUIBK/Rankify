import os
from rankify.utils.file_download import download_file
from rankify.utils.pre_defined_datasets import HF_PRE_DEFIND_DATASET
from pathlib import Path

def get_cache_dir():
    """Get cache directory, with fallback if not set"""
    if 'RERANKING_CACHE_DIR' not in os.environ:
        DEFAULT_CACHE_DIR = str(Path.home() / ".cache" / "rankify")
        os.environ['RERANKING_CACHE_DIR'] = DEFAULT_CACHE_DIR
        Path(DEFAULT_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    return os.environ['RERANKING_CACHE_DIR']


class DownloadManger:
    @staticmethod
    def download(retriever: str, dataset: str, force_download: bool = True) ->str:
        cache_dir = get_cache_dir()


        if retriever not in HF_PRE_DEFIND_DATASET:
            raise FileNotFoundError(f"Retriever {retriever} Not Supported yet. Please choose another retriever.\nCheck Dataset.available_dataset()")
        if dataset not in HF_PRE_DEFIND_DATASET[retriever]:
            raise FileNotFoundError(f"Dataset {dataset} Not Supported yet. Please choose another dataset.\nCheck Dataset.available_dataset()")

        filename = HF_PRE_DEFIND_DATASET[retriever][dataset]['filename']
        if '-' in dataset:
            dataset_name, dataset_split = dataset.split('-', 1)
        else:
            dataset_name = dataset
        urls = HF_PRE_DEFIND_DATASET[retriever][dataset]['url']
        path = os.path.join(cache_dir, 'dataset', retriever, dataset_name)
        file_path = os.path.join(path, filename)

        # If force_download is False and file already exists, skip downloading
        if not force_download and os.path.exists(file_path):
            print(f"File {file_path} already exists. Skipping download.")
            return file_path

        for url in urls:
            return download_file(url, file_path, f"Downloading {retriever} {dataset_name} {filename}")


