"""
app.py (v3)
-----------
한국적 미학 아카이브 — Gradio 앱.

탭 구성
  1) 아카이브   : 시드 코퍼스를 관점 그리드 무드보드로 생성·미리보기·다운로드
  2) 업로드     : 반자동 태깅 (자동 제안 → 사용자 확정 → 코퍼스 추가 → 원리 증식 판정)
  3) 사이트 매핑: 군집·원리를 네 사이트에 배치 (작업 공간 — 초안)

분석 설정(임계값·최소 군집 크기)은 신규 업로드 군집이 '새 원리 후보'인지
판정하는 기준이며 UI 슬라이더로 조절한다.

CLIP/UMAP 미설치 환경에서도 아카이브와 수동 태깅은 동작한다.
"""

import json
import shutil
import zipfile
import tempfile
from pathlib import Path

import gradio as gr

import clusterer as C
import perspectives as P
import moodboard as M

CORPUS_PATH = "corpus/analysis.json"
TAGS_PATH = "tags/korean_tags.json"
PRIN_PATH = "principles.json"
IMG_DIR = Path("corpus/images")
OUT_HTML = "outputs/moodboard.html"
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}

IMG_DIR.mkdir(parents=True, exist_ok=True)
Path("outputs").mkdir(exist_ok=True)


# ── 데이터 헬퍼 ──────────────────────────────────────────

def _load():
    return (C.load_corpus(CORPUS_PATH), C.load_tags(TAGS_PATH), C.load_principles(PRIN_PATH))


def _save_corpus(corpus):
    json.dump(corpus, open(CORPUS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def _perspectives_of(categories: dict):
    """선택된 카테고리로부터 관점 도출 (형태=A·C, 재료=B, 환경=D·E)."""
    out = []
    cats = set(categories)
    if cats & {"A_proportion", "C_form_principle"}:
        out.append("form")
    if "B_material" in cats:
        out.append("material")
    if cats & {"D_landscape", "E_sequence"}:
        out.append("environment")
    return out or ["form"]


# ── 1) 아카이브 ─────────────────────────────────────────

def build_archive(threshold, min_size):
    corpus, tags, prin = _load()
    M.generate_moodboard_html(corpus, prin, tags, output_path=OUT_HTML,
                              images_src_dir=str(IMG_DIR),
                              settings={"threshold": float(threshold), "min_size": int(min_size)})
    html = Path(OUT_HTML).read_text(encoding="utf-8")
    # Gradio 내 미리보기는 iframe srcdoc로 (스크립트 동작 보장). 다운로드 파일이 정본.
    srcdoc = html.replace('"', "&quot;")
    preview = f'<iframe style="width:100%;height:760px;border:.5px solid #e6e4de;border-radius:12px" srcdoc="{srcdoc}"></iframe>'
    # 관점별 요약
    summary = []
    for p in ("form", "material", "environment"):
        cs = C.clusters_for_perspective(corpus, p)
        summary.append(f"- {p}: {len(cs)}군집 ({sum(c['size'] for c in cs)}장)")
    return preview, OUT_HTML, "아카이브 생성 완료\n" + "\n".join(summary)


# ── 2) 반자동 태깅 ───────────────────────────────────────

def _save_uploads(files):
    """업로드(이미지/zip)를 임시폴더에 풀고 safe 이름 경로 리스트 반환."""
    tmp = Path(tempfile.mkdtemp())
    paths = []
    for f in files or []:
        fp = Path(f.name)
        if fp.suffix.lower() == ".zip":
            with zipfile.ZipFile(fp) as z:
                z.extractall(tmp)
            for img in tmp.rglob("*"):
                if img.suffix.lower() in SUPPORTED and img.stat().st_size > 1000:
                    paths.append(str(img))
        elif fp.suffix.lower() in SUPPORTED:
            dst = tmp / fp.name
            shutil.copy2(fp, dst)
            paths.append(str(dst))
    return paths


def suggest_tags(files):
    """업로드 이미지에서 카테고리별 상위 태그를 '자동 제안'."""
    tags = C.load_tags(TAGS_PATH)
    paths = _save_uploads(files)
    cat_keys = list(tags.keys())
    empty = [gr.update(choices=tags[c]["tags"], value=[]) for c in cat_keys]
    if not paths:
        return (*empty, "이미지를 업로드해주세요.", {"paths": []})

    proposals = {c: {} for c in cat_keys}
    note = f"{len(paths)}장 업로드됨. "
    try:
        from tagger import score_image, _build_tag_embeddings  # CLIP 필요
        tag_emb = _build_tag_embeddings(tags)
        for pth in paths:
            r = score_image(pth, tag_emb, top_k=3)
            for c in cat_keys:
                for t in r[c]["top_tags"]:
                    proposals[c][t] = proposals[c].get(t, 0) + 1
        note += "자동 제안 태그를 검토·수정 후 확정하세요. (신뢰 높은 항목 사전 체크됨)"
        updates = []
        for c in cat_keys:
            chosen = [t for t, n in sorted(proposals[c].items(), key=lambda x: -x[1])[:3]]
            updates.append(gr.update(choices=tags[c]["tags"], value=chosen))
    except Exception as e:
        note += f"(CLIP 미설치/오류: {e} — 수동으로 태그를 선택하세요)"
        updates = empty
    return (*updates, note, {"paths": paths})


def confirm_cluster(label, a, b, c, d, e, free_tags, threshold, min_size, state):
    corpus, tags, prin = _load()
    paths = (state or {}).get("paths", [])
    if not paths:
        return "먼저 이미지를 업로드하고 태그를 제안받으세요.", gr.update()
    if not label:
        label = "신규 군집"

    categories = {}
    for key, vals in (("A_proportion", a), ("C_form_principle", c),
                      ("B_material", b), ("D_landscape", d), ("E_sequence", e)):
        if vals:
            categories[key] = list(vals)
    extra = [t.strip() for t in (free_tags or "").split(",") if t.strip()]

    # 코퍼스에 이미지 복사 (safe 이름)
    members = []
    for pth in paths:
        sname = M.safe_name(Path(pth).name)
        dst = IMG_DIR / sname
        if Path(pth).resolve() != dst.resolve():
            shutil.copy2(pth, dst)
        members.append(Path(pth).name)

    # 원리 증식 판정
    centroids, tag_index = C.principle_centroids(corpus, tags)
    profile = {k: {t: 1.0 for t in v} for k, v in categories.items()}
    verdict = C.assess_cluster(profile, centroids, tag_index,
                               threshold=float(threshold), min_size=int(min_size), size=len(members))

    new_id = f"user_{len(corpus['clusters'])+1:02d}"
    new_cluster = {
        "id": new_id, "perspectives": _perspectives_of(categories),
        "set": "사용자 업로드", "label": label, "members": members,
        "categories": categories, "common_tags": extra,
        "palette": {"named": [], "hex": [], "verified": False},
        "analysis": "", "image_assignment": "user",
    }

    if verdict["status"] == "existing":
        new_cluster["principles"] = [verdict["principle"]]
        msg = (f"군집 '{label}' 추가됨 → 기존 원리 {verdict['principle']}에 연결 "
               f"(유사도 {verdict['similarity']}).")
    else:
        new_cluster["principles"] = []
        new_cluster["new_principle_candidate"] = True
        msg = (f"군집 '{label}' 추가됨 → 기존 7원리로 설명되지 않음 "
               f"(최근접 {verdict['nearest_principle']}, 유사도 {verdict['similarity']} < 임계 {threshold}).\n"
               f"'새 원리'로 승격하려면 아래 원리 정의를 작성해 승인하세요.")

    corpus["clusters"].append(new_cluster)
    _save_corpus(corpus)
    return msg, gr.update(value=new_id)


def approve_principle(cluster_id, name, definition):
    if not cluster_id or not name:
        return "군집 id와 원리 이름이 필요합니다."
    prin_doc = json.load(open(PRIN_PATH, encoding="utf-8"))
    next_id = f"{len(prin_doc['principles'])+1:02d}"
    prin_doc["principles"].append({
        "id": next_id, "name_ko": name, "color": "#888780",
        "definition": definition or "", "description": "",
        "modern_translation": [], "feasibility": "unknown",
        "source_clusters": [cluster_id],
    })
    json.dump(prin_doc, open(PRIN_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    corpus = C.load_corpus(CORPUS_PATH)
    for cl in corpus["clusters"]:
        if cl["id"] == cluster_id:
            cl["principles"] = [next_id]
            cl.pop("new_principle_candidate", None)
    _save_corpus(corpus)
    return f"새 원리 {next_id} '{name}' 추가 및 군집 {cluster_id} 연결 완료. (9번 이상은 그리드에서 번호로 표기)"


# ── UI ──────────────────────────────────────────────────

def build_ui():
    tags = C.load_tags(TAGS_PATH)
    with gr.Blocks(title="산정 · 미학 아카이브") as demo:
        gr.Markdown("# 산정 · 미학 아카이브\n관점(형태/재료/환경)으로 군집을 보고, 7원리를 오버레이로 얹는 리서치 아카이브.")
        with gr.Row():
            thr = gr.Slider(0.40, 0.90, value=0.55, step=0.01, label="새 원리 임계값 (낮을수록 보수적)")
            msz = gr.Slider(2, 8, value=3, step=1, label="새 원리 최소 군집 크기")

        with gr.Tab("아카이브"):
            gen = gr.Button("아카이브 생성 / 새로고침", variant="primary")
            arch_status = gr.Textbox(label="상태", interactive=False, lines=4)
            arch_html = gr.HTML()
            arch_file = gr.File(label="무드보드 HTML 다운로드 (인터랙티브 정본)")
            gen.click(build_archive, [thr, msz], [arch_html, arch_file, arch_status])

        with gr.Tab("업로드 (반자동 태깅)"):
            up = gr.File(label="이미지/zip 업로드", file_count="multiple",
                         file_types=[".jpg", ".jpeg", ".png", ".webp", ".zip"])
            sug = gr.Button("태그 자동 제안")
            up_note = gr.Textbox(label="안내", interactive=False)
            cb_a = gr.CheckboxGroup(tags["A_proportion"]["tags"], label="A 공간 비례")
            cb_c = gr.CheckboxGroup(tags["C_form_principle"]["tags"], label="C 조형 원리")
            cb_b = gr.CheckboxGroup(tags["B_material"]["tags"], label="B 재료 질감")
            cb_d = gr.CheckboxGroup(tags["D_landscape"]["tags"], label="D 풍경 관계")
            cb_e = gr.CheckboxGroup(tags["E_sequence"]["tags"], label="E 공간 시퀀스")
            label_in = gr.Textbox(label="군집 이름")
            free_in = gr.Textbox(label="추가 태그 (쉼표 구분)")
            up_state = gr.State({"paths": []})
            confirm = gr.Button("확정 & 코퍼스 추가", variant="primary")
            confirm_note = gr.Textbox(label="결과 / 원리 증식 판정", interactive=False, lines=4)
            new_cluster_id = gr.Textbox(label="추가된 군집 id", interactive=False)

            sug.click(suggest_tags, [up], [cb_a, cb_c, cb_b, cb_d, cb_e, up_note, up_state])
            confirm.click(confirm_cluster,
                          [label_in, cb_a, cb_b, cb_c, cb_d, cb_e, free_in, thr, msz, up_state],
                          [confirm_note, new_cluster_id])

            gr.Markdown("### 새 원리 승인 (후보일 때만)")
            np_name = gr.Textbox(label="새 원리 이름")
            np_def = gr.Textbox(label="정의 (1문장)")
            np_btn = gr.Button("새 원리로 승인")
            np_note = gr.Textbox(label="결과", interactive=False)
            np_btn.click(approve_principle, [new_cluster_id, np_name, np_def], [np_note])

        with gr.Tab("사이트 매핑"):
            gr.Markdown(
                "네 사이트(수원천로254 · 못골공원 · 남수동10-7 · 지동228-1)에 군집·원리를 "
                "배치하는 작업 공간 — 다음 단계에서 드래그 보드로 구현 예정.\n\n"
                "현재는 아카이브에서 군집을 확인하고, 사이트별 적용 원리를 메모로 정리하세요."
            )

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860, show_error=True)
