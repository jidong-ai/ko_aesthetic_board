"""
perspectives.py
---------------
관점(perspective)별로 어떤 카테고리 차원을 군집화에 쓸지 결정하는 마스크.

  형태(form)        = A 공간 비례 + C 조형 원리
  재료(material)    = B 재료 질감 (+ Lab 색·질감 벡터는 features/color.py에서 결합)
  환경(environment) = D 풍경 관계 + E 공간 시퀀스

이미지의 "카테고리별 태그 프로필"을 받아 관점에 해당하는 차원만 남긴 뒤,
군집화기(clusterer.py)가 쓸 1D 벡터로 평탄화한다.

프로필의 출처는 두 가지를 모두 허용한다.
  - 시드 27장: 수동 분석 태그 (present=1.0). CLIP 불필요.
  - 신규 업로드: CLIP 태그 친화도 점수.
두 경우 모두 동일한 dict 구조이면 그대로 동작한다.
"""

from typing import Dict, List

PERSPECTIVES: Dict[str, dict] = {
    "form": {
        "label_ko": "형태",
        "categories": ["A_proportion", "C_form_principle"],
        "use_color_feature": False,
    },
    "material": {
        "label_ko": "재료",
        "categories": ["B_material"],
        "use_color_feature": True,
    },
    "environment": {
        "label_ko": "환경",
        "categories": ["D_landscape", "E_sequence"],
        "use_color_feature": False,
    },
}

DEFAULT_PERSPECTIVE = "form"


def perspective_categories(perspective: str) -> List[str]:
    if perspective not in PERSPECTIVES:
        raise KeyError(f"알 수 없는 관점: {perspective} (가능: {list(PERSPECTIVES)})")
    return PERSPECTIVES[perspective]["categories"]


def build_tag_index(tags: dict) -> Dict[str, Dict[str, int]]:
    """korean_tags.json → {category: {tag: position}} 고정 인덱스(벡터 차원 안정화용)."""
    return {
        cat: {tag: i for i, tag in enumerate(data["tags"])}
        for cat, data in tags.items()
    }


def mask_profile(profile: dict, perspective: str) -> dict:
    """이미지 프로필에서 해당 관점 카테고리만 남긴다."""
    cats = perspective_categories(perspective)
    return {c: profile.get(c, {}) for c in cats}


def profile_to_vector(profile: dict, perspective: str,
                      tag_index: Dict[str, Dict[str, int]]) -> List[float]:
    """
    마스킹된 프로필을 군집화용 1D 벡터로 평탄화.
    관점에 포함된 카테고리의 태그 점수만 채우고 나머지는 0.

    profile 예:
      {"A_proportion": {"deep_overhang": 1.0, "low_eave_line": 1.0},
       "C_form_principle": {"horizontal_flow": 1.0}, ...}
    """
    cats = perspective_categories(perspective)
    dim = sum(len(tag_index[c]) for c in cats)
    vec = [0.0] * dim
    offset = 0
    for c in cats:
        idx = tag_index[c]
        scores = profile.get(c, {})
        for tag, pos in idx.items():
            vec[offset + pos] = float(scores.get(tag, 0.0))
        offset += len(idx)
    return vec


def stack_vectors(profiles: Dict[str, dict], perspective: str,
                  tag_index: Dict[str, Dict[str, int]]):
    """
    {image_id: profile} → (ids, matrix). numpy 없이도 동작하는 리스트 형태로 반환.
    matrix[i]가 ids[i]의 관점 벡터.
    """
    ids = list(profiles.keys())
    matrix = [profile_to_vector(profiles[i], perspective, tag_index) for i in ids]
    return ids, matrix
