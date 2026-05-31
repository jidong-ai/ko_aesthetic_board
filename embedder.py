"""
embedder.py
-----------
CLIP 기반 이미지 임베딩 추출기.
이미지를 512차원 벡터로 변환하고 캐싱한다.
"""

import os
import json
import hashlib
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Union

try:
    import torch
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("[embedder] CLIP 미설치 — pip install torch clip 필요")


CACHE_DIR = Path("outputs/embed_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_model():
    """CLIP 모델 로드 (최초 1회만)."""
    if not CLIP_AVAILABLE:
        raise RuntimeError("CLIP이 설치되지 않았습니다. requirements.txt 참고")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device


# 모듈 로드 시 1회만 초기화
_model, _preprocess, _device = None, None, None

def _ensure_model():
    global _model, _preprocess, _device
    if _model is None:
        _model, _preprocess, _device = _get_model()


def _image_hash(image_path: str) -> str:
    """이미지 파일 해시 (캐시 키)."""
    with open(image_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def embed_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    단일 이미지 → 512차원 CLIP 임베딩 반환.
    캐시가 있으면 캐시에서 로드.
    """
    image_path = str(image_path)
    cache_key = _image_hash(image_path)
    cache_file = CACHE_DIR / f"{cache_key}.npy"

    if cache_file.exists():
        return np.load(cache_file)

    _ensure_model()

    image = _preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(_device)
    with torch.no_grad():
        embedding = _model.encode_image(image)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)  # L2 정규화

    vec = embedding.cpu().numpy().squeeze()
    np.save(cache_file, vec)
    return vec


def embed_text(text: str) -> np.ndarray:
    """
    텍스트 → 512차원 CLIP 임베딩 반환.
    태그 유사도 계산에 사용.
    """
    _ensure_model()
    tokens = clip.tokenize([text]).to(_device)
    with torch.no_grad():
        embedding = _model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.cpu().numpy().squeeze()


def embed_batch(image_paths: list[str], verbose: bool = True) -> dict[str, np.ndarray]:
    """
    이미지 리스트 배치 임베딩.
    반환: {파일경로: 임베딩 벡터}
    """
    results = {}
    total = len(image_paths)
    for i, path in enumerate(image_paths):
        if verbose:
            print(f"  [{i+1}/{total}] {Path(path).name}")
        try:
            results[path] = embed_image(path)
        except Exception as e:
            print(f"  [오류] {path}: {e}")
    return results


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """코사인 유사도 계산."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
