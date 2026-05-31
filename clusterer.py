"""
clusterer.py (v3)
-----------------
세 가지 일을 한다.

1) 시드 코퍼스(corpus/analysis.json)의 사람-제작 군집을 관점별로 서빙.
   - 그리드 표시용. numpy/sklearn 없이 동작 (시드는 이미 군집되어 있음).
2) 신규 업로드 이미지의 관점-마스킹 프로필을 KMeans로 군집.
   - sklearn 있으면 사용, 없으면 단일 그룹으로 폴백.
3) 원리 증식: 신규 군집을 기존 7원리 중심점과 비교해
   임계값 미만 & 최소 크기 이상이면 '새 원리 후보'로 플래그.
"""

import json
import math
from typing import Dict, List, Optional

import perspectives as P


def load_corpus(path: str = "corpus/analysis.json") -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_tags(path: str = "tags/korean_tags.json") -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_principles(path: str = "principles.json") -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["principles"]


def clusters_for_perspective(corpus: dict, perspective: str) -> List[dict]:
    """시드 군집 중 해당 관점 뷰에 속하는 것만 (그리드 표시용)."""
    out = []
    for c in corpus["clusters"]:
        if perspective in c.get("perspectives", []):
            out.append({
                "id": c["id"],
                "label": c["label"],
                "size": len(c.get("members", [])),
                "members": c.get("members", []),
                "common_tags": c.get("common_tags", []),
                "palette": c.get("palette", {}),
                "principles": c.get("principles", []),
                "needs_images": c.get("needs_images", False),
            })
    return out


def _cluster_profile(cluster: dict, tag_index: dict) -> dict:
    """군집의 categories(존재 태그)를 카테고리별 score=1.0 프로필로 변환."""
    prof = {}
    for cat, tags in cluster.get("categories", {}).items():
        if cat in tag_index:
            prof[cat] = {t: 1.0 for t in tags if t in tag_index[cat]}
    return prof


def _all_vector(profile: dict, tag_index: dict) -> List[float]:
    """전체 카테고리(A~E)에 걸친 1D 벡터 — 원리 중심점 비교용."""
    vec = []
    for cat in tag_index:
        idx = tag_index[cat]
        sc = profile.get(cat, {})
        for t in idx:
            vec.append(float(sc.get(t, 0.0)))
    return vec


def _cosine(a: List[float], b: List[float]) -> float:
    s = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return s / (na * nb) if na and nb else 0.0


def principle_centroids(corpus: dict, tags: dict):
    """각 원리 id → 연결된 군집들의 평균 전체-카테고리 프로필 벡터."""
    tag_index = P.build_tag_index(tags)
    dim = sum(len(v) for v in tag_index.values())
    acc, cnt = {}, {}
    for c in corpus["clusters"]:
        v = _all_vector(_cluster_profile(c, tag_index), tag_index)
        for pid in c.get("principles", []):
            acc.setdefault(pid, [0.0] * dim)
            acc[pid] = [a + b for a, b in zip(acc[pid], v)]
            cnt[pid] = cnt.get(pid, 0) + 1
    centroids = {pid: [x / cnt[pid] for x in acc[pid]] for pid in acc}
    return centroids, tag_index


def assess_cluster(cluster_profile: dict, centroids: dict, tag_index: dict,
                   threshold: float = 0.55, min_size: int = 3, size: int = 0) -> dict:
    """
    신규 군집을 기존 원리에 매칭하거나 새 원리 후보로 분기.
    threshold·min_size는 app.py UI 슬라이더에서 전달.
    """
    v = _all_vector(cluster_profile, tag_index)
    best_pid, best = None, -1.0
    for pid, cen in centroids.items():
        s = _cosine(v, cen)
        if s > best:
            best, best_pid = s, pid
    if best < threshold and size >= min_size:
        return {"status": "candidate", "nearest_principle": best_pid, "similarity": round(best, 3)}
    return {"status": "existing", "principle": best_pid, "similarity": round(best, 3)}


def cluster_new_images(profiles: Dict[str, dict], perspective: str,
                       tag_index: dict, k: Optional[int] = None) -> Dict[str, int]:
    """
    신규 업로드 프로필들을 관점 마스킹 후 군집.
    sklearn 있으면 KMeans, 없으면 단일 그룹(라벨 0)으로 폴백.
    profiles: {image_id: 카테고리별 태그 프로필}
    """
    ids, mat = P.stack_vectors(profiles, perspective, tag_index)
    n = len(ids)
    if n == 0:
        return {}
    if n < 3:
        return {ids[i]: 0 for i in range(n)}
    try:
        import numpy as np
        from sklearn.cluster import KMeans
        kk = k or max(2, round(n ** 0.5))
        labels = KMeans(n_clusters=min(kk, n), n_init=10,
                        random_state=42).fit_predict(np.array(mat)).tolist()
    except Exception:
        labels = [0] * n
    return {ids[i]: int(labels[i]) for i in range(n)}


if __name__ == "__main__":
    corpus = load_corpus()
    tags = load_tags()
    for persp in ("form", "material", "environment"):
        cs = clusters_for_perspective(corpus, persp)
        print(f"[{persp}] {len(cs)} clusters: " + ", ".join(c["label"] for c in cs))
    cen, tidx = principle_centroids(corpus, tags)
    print("principle centroids:", sorted(cen.keys()))
