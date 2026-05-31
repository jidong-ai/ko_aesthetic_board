"""
tagger.py
---------
korean_tags.json 기반으로 이미지에 A~D 카테고리 태그를 자동 부여.
CLIP 텍스트-이미지 유사도로 각 태그 점수를 계산한다.
"""

import json
import numpy as np
from pathlib import Path
from typing import Union

from embedder import embed_image, embed_text, cosine_similarity

TAGS_PATH = Path("tags/korean_tags.json")


def load_tags() -> dict:
    with open(TAGS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_tag_embeddings(tags: dict) -> dict:
    """
    태그 사전의 모든 태그를 미리 임베딩.
    {category: {tag: embedding}} 구조로 반환.
    """
    tag_embeddings = {}
    for category, data in tags.items():
        tag_embeddings[category] = {}
        for tag in data["tags"]:
            # 태그를 자연어 프롬프트로 변환해서 임베딩 품질 향상
            prompt = _tag_to_prompt(tag, data["label_en"])
            tag_embeddings[category][tag] = embed_text(prompt)
    return tag_embeddings


def _tag_to_prompt(tag: str, category_label: str) -> str:
    """
    태그 키워드를 CLIP이 잘 이해하는 자연어 프롬프트로 변환.
    ex. "low_eave_line" → "a photo showing low eave line in Korean architecture"
    """
    readable = tag.replace("_", " ")
    return f"a photograph showing {readable}, Korean traditional architecture, {category_label}"


def score_image(
    image_path: Union[str, Path],
    tag_embeddings: dict = None,
    top_k: int = 3
) -> dict:
    """
    단일 이미지에 대한 전체 태그 점수 계산.

    반환 예시:
    {
      "A_proportion": {
        "scores": {"low_eave_line": 0.82, ...},
        "top_tags": ["low_eave_line", "horizontal_dominance", "deep_overhang"],
        "category_score": 0.76,
        "label_ko": "공간 비례"
      },
      ...
      "dominant_category": "A_proportion"
    }
    """
    if tag_embeddings is None:
        tags = load_tags()
        tag_embeddings = _build_tag_embeddings(tags)
    else:
        tags = load_tags()

    img_embedding = embed_image(image_path)
    result = {}
    category_scores = {}

    for category, cat_embeddings in tag_embeddings.items():
        tag_scores = {}
        for tag, tag_emb in cat_embeddings.items():
            tag_scores[tag] = cosine_similarity(img_embedding, tag_emb)

        # 카테고리 내 상위 태그 정렬
        sorted_tags = sorted(tag_scores.items(), key=lambda x: x[1], reverse=True)
        top_tags = [t for t, _ in sorted_tags[:top_k]]
        category_avg = float(np.mean([s for _, s in sorted_tags[:top_k]]))

        result[category] = {
            "scores": tag_scores,
            "top_tags": top_tags,
            "category_score": category_avg,
            "label_ko": tags[category]["label_ko"],
            "label_en": tags[category]["label_en"]
        }
        category_scores[category] = category_avg

    # 지배 카테고리 (가장 높은 평균 점수)
    result["dominant_category"] = max(category_scores, key=category_scores.get)
    result["image_path"] = str(image_path)

    return result


def tag_batch(image_paths: list[str], verbose: bool = True) -> list[dict]:
    """
    이미지 리스트 배치 태깅.
    태그 임베딩은 1회만 계산해서 재사용.
    """
    print("[tagger] 태그 임베딩 사전 구축 중...")
    tags = load_tags()
    tag_embeddings = _build_tag_embeddings(tags)
    print("[tagger] 완료. 이미지 태깅 시작...")

    results = []
    total = len(image_paths)
    for i, path in enumerate(image_paths):
        if verbose:
            print(f"  [{i+1}/{total}] {Path(path).name}")
        try:
            result = score_image(path, tag_embeddings)
            results.append(result)
        except Exception as e:
            print(f"  [오류] {path}: {e}")

    return results


def get_dominant_category_color(category: str) -> str:
    """카테고리별 UI 색상 코드."""
    colors = {
        "A_proportion":    "#3D6B4F",  # 녹색
        "B_material":      "#8A7040",  # 황토
        "C_form_principle":"#2C3E6B",  # 남색
        "D_landscape":     "#6B3D3D",  # 적갈색
    }
    return colors.get(category, "#888888")


def format_tag_result_for_display(result: dict) -> dict:
    """
    무드보드 UI 표시용으로 결과 포맷 정리.
    """
    dominant = result.get("dominant_category", "")
    return {
        "image_path": result["image_path"],
        "dominant_category": dominant,
        "dominant_label_ko": result.get(dominant, {}).get("label_ko", ""),
        "dominant_color": get_dominant_category_color(dominant),
        "top_tags": result.get(dominant, {}).get("top_tags", []),
        "all_categories": {
            cat: {
                "label_ko": data["label_ko"],
                "top_tags": data["top_tags"],
                "score": round(data["category_score"], 3)
            }
            for cat, data in result.items()
            if cat not in ("dominant_category", "image_path")
        }
    }
