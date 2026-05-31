"""
moodboard.py (v3)
-----------------
시드 코퍼스를 '관점 토글 + 군집 그리드 + 7원리 오버레이' HTML로 렌더.
- 관점: 형태 / 재료 / 환경 (환경은 현재 D 위주, E는 step2 보강 예정)
- 군집 카드: 썸네일 + 원리 배지(번호+색점, 9번 이상은 번호만)
- 사이드바: 원리 필터 / 선택 상세(팔레트) / 분석 설정(임계값·최소 군집 크기)
- 파일명 공백은 자동으로 '_'로 치환해 images/<safe>에서 로드. 없으면 팔레트 타일.

generate_moodboard_html(corpus, principles, tags, output_path, images_src_dir)
"""

import json
import shutil
from pathlib import Path
from typing import Optional

import clusterer as C


def safe_name(filename: str) -> str:
    """파일명 공백/괄호 등을 로딩 안전한 형태로. 공백·괄호 → '_'."""
    out = filename.strip()
    for ch in (" ", "(", ")", "'", '"'):
        out = out.replace(ch, "_")
    return out


def _cluster_sims(corpus: dict, tags: dict) -> dict:
    """각 군집의 (가장 가까운 원리와의) 유사도 — 설정 슬라이더 미리보기용."""
    centroids, tag_index = C.principle_centroids(corpus, tags)
    sims = {}
    for c in corpus["clusters"]:
        prof = C._cluster_profile(c, tag_index)
        v = C._all_vector(prof, tag_index)
        best = max((C._cosine(v, cen) for cen in centroids.values()), default=0.0)
        sims[c["id"]] = round(best, 3)
    return sims


def _copy_member_images(corpus: dict, images_src_dir: str, out_dir: Path):
    """member 사진을 출력 images/ 로 safe 이름으로 복사 (존재하는 것만)."""
    src = Path(images_src_dir)
    dst = out_dir / "images"
    dst.mkdir(parents=True, exist_ok=True)
    seen = set()
    for c in corpus["clusters"]:
        for m in c.get("members", []):
            if m in seen:
                continue
            seen.add(m)
            p = src / m
            if p.exists():
                shutil.copy2(p, dst / safe_name(m))


def generate_moodboard_html(corpus: dict, principles: list, tags: dict,
                            output_path: str = "outputs/moodboard.html",
                            images_src_dir: str = "corpus/images",
                            settings: Optional[dict] = None) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _copy_member_images(corpus, images_src_dir, output_path.parent)

    settings = settings or {"threshold": 0.55, "min_size": 3}
    sims = _cluster_sims(corpus, tags)

    pcolor = {p["id"]: p.get("color", "#888780") for p in principles}
    pname = {p["id"]: p["name_ko"] for p in principles}
    pshort = {p["id"]: p["name_ko"].split()[0] for p in principles}

    persp_caption = {
        "form": "포함: 공간 비례(A) · 조형 원리(C)",
        "material": "포함: 재료 질감(B) + 색·질감 벡터",
        "environment": "포함: 풍경 관계(D) · 공간 시퀀스(E) — 현재 D 위주",
    }
    pdata = {}
    for persp in ("form", "material", "environment"):
        rows = []
        for c in C.clusters_for_perspective(corpus, persp):
            rows.append({
                "id": c["id"], "label": c["label"], "size": c["size"],
                "members": [safe_name(m) for m in c["members"]],
                "tags": c["common_tags"],
                "palette": c["palette"].get("hex", []) or [],
                "palette_named": c["palette"].get("named", []),
                "principles": c["principles"],
                "needs": c["needs_images"],
            })
        pdata[persp] = {"caption": persp_caption[persp], "clusters": rows}

    uniq = []
    seen = set()
    for c in corpus["clusters"]:
        if c["id"] in seen:
            continue
        seen.add(c["id"])
        uniq.append({"id": c["id"], "size": len(c.get("members", [])), "sim": sims.get(c["id"], 0.0)})

    blob = {
        "pdata": pdata, "pcolor": pcolor, "pname": pname, "pshort": pshort,
        "uniq": uniq, "settings": settings,
    }
    html = _TEMPLATE.replace("/*__DATA__*/", json.dumps(blob, ensure_ascii=False))
    output_path.write_text(html, encoding="utf-8")
    return str(output_path)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>산정 · 미학 아카이브</title>
<style>
:root{--bg:#F7F6F3;--surface:#fff;--border:#E6E4DE;--text:#1A1916;--muted:#8C8A83;--hint:#B4B2A9}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'Apple SD Gothic Neo','Noto Sans KR',system-ui,sans-serif;font-size:14px;padding:20px}
.bar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:14px}
.title{font-size:18px;font-weight:600}
.nav{display:flex;gap:6px;flex-wrap:wrap}
.pill{font-size:13px;padding:6px 11px;border-radius:8px;border:.5px solid #d8d6cf;background:transparent;color:var(--muted);cursor:pointer}
.pill.on{background:#efeee9;color:var(--text)}
.seg{display:inline-flex;border:.5px solid #d8d6cf;border-radius:8px;overflow:hidden}
.seg button{font-size:13px;padding:7px 16px;border:0;background:transparent;color:var(--muted);cursor:pointer}
.seg button.active{background:var(--text);color:#fff}
.cap{font-size:12px;color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 248px;gap:14px;align-items:start;margin-top:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card{background:var(--surface);border:.5px solid var(--border);border-radius:12px;padding:12px;cursor:pointer}
.card:hover{border-color:#cfcdc6}
.thumbs{display:grid;grid-template-columns:repeat(2,1fr);gap:4px;margin:8px 0}
.th{aspect-ratio:1;border-radius:6px;background:#efeee9;background-size:cover;background-position:center}
.badge{display:inline-flex;align-items:center;gap:4px;font-size:12px;padding:2px 8px;border-radius:20px;background:#efeee9;color:var(--muted);margin:2px 4px 0 0}
.dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.panel{background:var(--surface);border:.5px solid var(--border);border-radius:12px;padding:12px;margin-bottom:12px}
.lbl{font-size:12px;color:var(--muted);margin:0 0 8px}
.chip{font-size:12px;padding:4px 9px;border-radius:20px;border:.5px solid var(--border);background:transparent;color:var(--muted);cursor:pointer;display:inline-flex;align-items:center;gap:5px;margin:0 4px 6px 0}
.chip.on{background:#efeee9;color:var(--text)}
.sw{width:24px;height:24px;border-radius:5px;border:.5px solid var(--border)}
.row{display:flex;align-items:center;gap:10px;margin:8px 0}
input[type=range]{flex:1}
.needs{font-size:11px;color:#A32D2D}
</style></head><body>
<div class="bar">
  <div class="title">산정 · 미학 아카이브</div>
  <div class="nav">
    <button class="pill on">아카이브</button>
    <button class="pill" onclick="alert('사이트 매핑은 앱의 별도 탭에서 열립니다')">사이트 매핑</button>
    <button class="pill" onclick="alert('이중축 동시뷰는 서브 탭에서 열립니다')">이중축 뷰</button>
  </div>
</div>
<div class="row" style="flex-wrap:wrap">
  <div class="seg" id="seg">
    <button class="active" data-p="form" onclick="setP('form')">형태</button>
    <button data-p="material" onclick="setP('material')">재료</button>
    <button data-p="environment" onclick="setP('environment')">환경</button>
  </div>
  <span id="cap" class="cap"></span>
</div>
<div class="layout">
  <div><div class="grid" id="grid"></div></div>
  <div>
    <div class="panel"><p class="lbl">원리 필터 (다대다 오버레이)</p><div id="chips"></div>
      <p style="font-size:11px;color:var(--hint);margin:4px 0 0">9번 이상은 색 없이 번호로 표기</p></div>
    <div class="panel" id="sel"><p class="lbl">선택 정보</p>
      <p style="font-size:13px;color:var(--hint);margin:0">군집 카드를 누르면 원리·팔레트 표시</p></div>
    <div class="panel"><p class="lbl">분석 설정 (신규 업로드 군집 판정)</p>
      <div class="row" style="margin:6px 0"><span style="font-size:12px;min-width:80px;color:var(--muted)">새 원리 임계값</span>
        <input type="range" id="thr" min="0.40" max="0.90" step="0.01"><span id="thrv" style="font-size:12px;min-width:30px;text-align:right"></span></div>
      <div class="row" style="margin:6px 0"><span style="font-size:12px;min-width:80px;color:var(--muted)">최소 군집 크기</span>
        <input type="range" id="msz" min="2" max="8" step="1"><span id="mszv" style="font-size:12px;min-width:30px;text-align:right"></span></div>
      <div style="background:#efeee9;border-radius:8px;padding:8px 10px;margin-top:6px;font-size:13px">
        현재 코퍼스 기준 임계 미만 군집: <span id="cand" style="font-weight:600">0</span>개</div>
    </div>
  </div>
</div>
<script>
const D = /*__DATA__*/;
const CN='①②③④⑤⑥⑦⑧⑨⑩⑪⑫';
let cur='form', filt=new Set();
function pbadge(p){const col=D.pcolor[p]||'#888780';const idx=(['01','02','03','04','05','06','07','08','09','10','11','12'].indexOf(p));const sym=idx>=0&&idx<8?CN[idx]:('#'+p);const dot=idx<8?('<span class="dot" style="background:'+col+'"></span>'):'';return '<span class="badge" title="'+(D.pname[p]||p)+'">'+dot+sym+'</span>';}
function render(){
  const blk=D.pdata[cur];document.getElementById('cap').textContent=blk.caption;
  let h='';
  blk.clusters.forEach(c=>{
    if(filt.size && ![...filt].some(f=>c.principles.includes(f)))return;
    let thumbs='';const ms=c.members.slice(0,4);
    if(ms.length){ms.forEach(m=>{thumbs+='<div class="th" style="background-image:url(\'images/'+m+'\')"></div>';});}
    else{thumbs='<div class="th"></div><div class="th"></div>';}
    let bs=c.principles.map(pbadge).join('');
    let need=c.needs?'<span class="needs">사진 필요</span>':'';
    h+='<div class="card" onclick="sel(\''+c.id+'\')"><div style="display:flex;justify-content:space-between;align-items:baseline"><span style="font-weight:600">'+c.label+'</span><span style="font-size:12px;color:var(--hint)">'+c.size+'장 '+need+'</span></div><div class="thumbs">'+thumbs+'</div><div>'+bs+'</div></div>';
  });
  document.getElementById('grid').innerHTML=h||'<p class="lbl">선택한 원리를 띠는 군집이 없습니다.</p>';
}
function setP(p){cur=p;document.querySelectorAll('#seg button').forEach(b=>b.classList.toggle('active',b.dataset.p===p));render();}
function chips(){let h='';Object.keys(D.pname).sort().forEach(p=>{const idx=parseInt(p,10)-1;const dot=idx<8?('<span class="dot" style="background:'+D.pcolor[p]+'"></span>'):'';h+='<button class="chip" data-p="'+p+'" onclick="tf(\''+p+'\')">'+dot+CN[idx]+' '+(D.pshort[p]||'')+'</button>';});document.getElementById('chips').innerHTML=h;}
function tf(p){filt.has(p)?filt.delete(p):filt.add(p);document.querySelectorAll('.chip').forEach(c=>c.classList.toggle('on',filt.has(c.dataset.p)));render();}
function sel(id){let cl=null;for(const k in D.pdata){const f=D.pdata[k].clusters.find(x=>x.id===id);if(f){cl=f;break;}}if(!cl)return;
  const pr=cl.principles.map(p=>'<span class="badge" title="'+(D.pname[p]||p)+'" style="margin:0 4px 4px 0"><span class="dot" style="background:'+(D.pcolor[p]||'#888')+'"></span>'+CN[parseInt(p,10)-1]+' '+(D.pname[p]||'')+'</span>').join('');
  let sw='';(cl.palette.length?cl.palette:[]).forEach(h=>sw+='<span class="sw" style="background:'+h+'"></span>');
  let named=cl.palette_named&&cl.palette_named.length?('<p style="font-size:12px;color:var(--muted);margin:6px 0 0">'+cl.palette_named.join(' · ')+'</p>'):'';
  let tg=cl.tags.map(t=>'<span class="badge">'+t+'</span>').join('');
  document.getElementById('sel').innerHTML='<p class="lbl">선택 · '+cl.label+'</p><p style="font-size:13px;margin:0 0 8px">이미지 '+cl.size+'장</p><div style="margin-bottom:10px">'+pr+'</div><p class="lbl" style="margin:0 0 5px">태그</p><div style="margin-bottom:10px">'+tg+'</div><p class="lbl" style="margin:0 0 5px">팔레트</p><div style="display:flex;gap:6px">'+sw+'</div>'+named;
}
function recalc(){const thr=+document.getElementById('thr').value,msz=+document.getElementById('msz').value;
  document.getElementById('thrv').textContent=thr.toFixed(2);document.getElementById('mszv').textContent=msz;
  document.getElementById('cand').textContent=D.uniq.filter(c=>c.sim<thr&&c.size>=msz).length;}
document.getElementById('thr').value=D.settings.threshold;document.getElementById('msz').value=D.settings.min_size;
document.getElementById('thr').oninput=recalc;document.getElementById('msz').oninput=recalc;
chips();render();recalc();
</script></body></html>"""


if __name__ == "__main__":
    corpus = C.load_corpus("analysis.json")
    tags = C.load_tags("korean_tags.json")
    principles = C.load_principles("principles.json")
    out = generate_moodboard_html(corpus, principles, tags,
                                  output_path="outputs/moodboard.html",
                                  images_src_dir="corpus/images")
    print("generated:", out)
