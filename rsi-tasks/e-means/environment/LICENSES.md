# Public inputs

Faiss source: Meta Platforms, Inc. and affiliates, MIT license. The complete
upstream LICENSE is retained in both source copies. Source:
https://github.com/facebookresearch/faiss/tree/b14b3d693161c7b1cbc5f2e398c8234b42b04c8b

DEEP1B: Yandex Research; Artem Babenko and Victor Lempitsky,
“Efficient Indexing of Billion-Scale Datasets of Deep Descriptors,” CVPR 2016.
The official release is CC BY 4.0:
https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search
and https://creativecommons.org/licenses/by/4.0/ . This task downloads the
original-header first 100 million base vectors and public 10K queries without
changing vector values; it uses the pinned paper's subsets and validation/test
split. Attribution and download identities accompany the data.

Python wheels retain their embedded license files. NVIDIA CUDA compatibility
libraries come from NVIDIA's official Ubuntu repository under NVIDIA's terms;
the Docker build downloads and extracts them locally. No binary package or
dataset is included in this source task directory.
