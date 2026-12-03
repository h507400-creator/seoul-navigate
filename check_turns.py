# check_turns.py — 회전 제한 반영 그래프를 저장 파일로 바로 검사
import geopandas as gpd, pandas as pd, numpy as np, networkx as nx, os, time

BASE, CRS_M = r"C:\전전심설\hw3\team_project", 5186
t0 = time.time()
seg   = gpd.read_file(os.path.join(BASE, "seoul_segments_final.gpkg"))
nodes = gpd.read_file(os.path.join(BASE, "seoul_nodes.gpkg"))
rst   = pd.read_csv(os.path.join(BASE, "restrictions.csv"))
print(f"로드 {time.time()-t0:.0f}초")

# ---------- 그래프 (본 코드 12번과 같은 규칙) ----------
G = nx.DiGraph()
def add_short(u, v, a):
    if G.has_edge(u, v) and G[u][v]["length"] <= a["length"]: return
    G.add_edge(u, v, **a)

for r in seg.itertuples(index=False):
    s_ = str(r.oneway).strip().lower()
    rev = s_ == "-1"; one = s_ in ("yes", "true", "1") or rev
    if s_ in ("nan", "none", "") and (str(r.highway) in ("motorway", "motorway_link", "trunk_link")
                                      or str(getattr(r, "junction", "")) in ("roundabout", "circular")):
        one = True
    a = dict(length=r.length, fun=r.fun, tree=r.tree_s, green=r.green_s, water=r.water_s,
             culture=r.culture_s, smooth=r.smooth_s, curve=r.curve_s, straight=r.straight_s,
             way=int(r.id), expwy=bool(r.is_expwy), tunnel=bool(r.is_tunnel),
             rank=int(r.road_rank), spd=bool(r.has_spd))
    u, v = int(r.u), int(r.v)
    if rev: add_short(v, u, a)
    else:
        add_short(u, v, a)
        if not one: add_short(v, u, a)

# ---------- 회전 제한: 제한 교차로만 진입 방향별로 쪼갬 ----------
NO = {(int(f), int(v), int(t)) for k, f, v, t in rst.itertuples(index=False) if k.startswith("no_")}
ONLY = {}
for k, f, v, t in rst.itertuples(index=False):
    if k.startswith("only_"): ONLY.setdefault((int(f), int(v)), set()).add(int(t))
def turn_ok(wi, y, wo):
    if (wi, y, wo) in NO: return False
    if (wi, y) in ONLY and wo not in ONLY[(wi, y)]: return False
    return True

USE_TURNS = True        # False로 바꾸면 회전 제한 없이 비교
VIA = set()
if USE_TURNS:
    VIA = ({v for _, v, _ in NO} | {v for _, v in ONLY}) & set(G.nodes)
    blk = 0
    for y in VIA:
        ins, outs = list(G.in_edges(y, data=True)), list(G.out_edges(y, data=True))
        for x, _, di in ins:
            vy = ("t", y, x)
            G.add_edge(x, vy, **di)
            for _, z, do in outs:
                if turn_ok(di["way"], y, do["way"]): G.add_edge(vy, z, **do)
                else: blk += 1
            G.remove_edge(x, y)
    print(f"회전 제한 교차로 {len(VIA):,}개 / 막은 회전 {blk:,}개")

big = max(nx.strongly_connected_components(G), key=len)
print(f"강한 연결 {len(big)/G.number_of_nodes()*100:.1f}% / 그래프 {time.time()-t0:.0f}초")

# ---------- 출발·도착 후보 ----------
ok = set()
for x, y, d in G.edges(data=True):
    if not d["expwy"] and not d["tunnel"]:
        ok.update(n for n in (x, y) if isinstance(n, int))
ok = (ok - VIA) & big
cand = nodes[nodes["id"].isin(ok)].to_crs(CRS_M).reset_index(drop=True)
def nn(la, lo):
    q = gpd.GeoSeries(gpd.points_from_xy([lo], [la]), crs=4326).to_crs(CRS_M).iloc[0]
    return int(cand.loc[cand.distance(q).idxmin(), "id"])

# ---------- 경로 탐색 ----------
EL = list(G.edges()); LEN = np.array([G.edges[e]["length"] for e in EL])
FEAT = {k: np.array([G.edges[e][k] for e in EL])
        for k in ["fun", "tree", "green", "water", "culture", "smooth", "curve", "straight"]}
def route(a, b, pref):
    pen = np.zeros(len(LEN))
    for k, w in pref.items(): pen += w * (1 - FEAT[k])
    for e, c in zip(EL, LEN * (1 + pen)): G.edges[e]["cost"] = c
    return nx.bidirectional_dijkstra(G, a, b, weight="cost" if pref else "length")[1]
def km(p): return sum(G[x][y]["length"] for x, y in zip(p, p[1:])) / 1000
def route_capped(a, b, pref, iters=4):
    base = km(route(a, b, {}))
    lo, hi, best = 0.0, 50.0, None
    for _ in range(iters):
        k = (lo + hi) / 2
        p = route(a, b, {key: w * k for key, w in pref.items()})
        if km(p) / base - 1 <= 0.30: best, lo = p, k
        else: hi = k
    return best or route(a, b, {})
def violations(p):
    n = 0
    for x, y, z in zip(p, p[1:], p[2:]):
        yo = y[1] if isinstance(y, tuple) else y
        if G[x][y]["way"] != G[y][z]["way"] and not turn_ok(G[x][y]["way"], yo, G[y][z]["way"]):
            n += 1
    return n

TESTS = [
    ("건대입구역 → 서울숲",     37.5405, 127.0700, 37.5444, 127.0374,  3.5),
    ("강남역 → 양재시민의숲",    37.4979, 127.0276, 37.4705, 127.0380,  3.1),
    ("서울역 → 압구정역",       37.5547, 126.9707, 37.5270, 127.0284,  8.8),
    ("신촌역 → 잠실역",         37.5552, 126.9369, 37.5133, 127.1001, 20.0),
    ("여의도역 → 고속터미널역",  37.5216, 126.9243, 37.5049, 127.0049,  8.8),
    ("경복궁역 → 정릉",         37.5759, 126.9735, 37.6025, 127.0057, None),
]
PRESETS = [("최단", {}), ("숲길", {"fun": 1}), ("가로수", {"tree": 1}), ("공원", {"green": 1}),
           ("강변", {"water": 1}), ("소통", {"smooth": 1}), ("직선", {"straight": 1}),
           ("곡선", {"curve": 1}), ("볼거리", {"culture": 1})]

print("\n[거리 비교 + 회전 제한 위반]")
tot = bad = 0
for nm, la1, lo1, la2, lo2, truth in TESTS:
    a, b = nn(la1, lo1), nn(la2, lo2)
    p0 = route(a, b, {})
    d = km(p0)
    t = f"네이버 {truth:4.1f} / 우리 {d:4.1f}km ({(d/truth-1)*100:+.0f}%)" if truth else f"우리 {d:4.1f}km"
    vs = []
    for lab, pref in PRESETS:
        p = p0 if not pref else route_capped(a, b, pref)
        v = violations(p); tot += 1; bad += bool(v)
        if v: vs.append(f"{lab} {v}건")
    print(f"  {nm:14s} {t}  위반: {', '.join(vs) if vs else '없음'}")
print(f"\n위반 있는 경로 {bad}/{tot}개   (전체 {time.time()-t0:.0f}초)")

# ---------- 경로를 지도에 그려서 눈으로 확인 ----------
import folium
from shapely.geometry import LineString

geo = seg.to_crs(4326).set_index(["u", "v"])["geometry"]
def orig(n):
    return n[1] if isinstance(n, tuple) else n

def path_coords(p):
    pts = []
    for x, y in zip(p, p[1:]):
        a, b = orig(x), orig(y)
        if a == b:                      # 가상 노드로 들어가는 구간 처리
            continue
        if (a, b) in geo.index:
            g = geo.loc[(a, b)]; g = g.iloc[0] if hasattr(g, "iloc") else g
            cs = list(g.coords)
        else:
            g = geo.loc[(b, a)]; g = g.iloc[0] if hasattr(g, "iloc") else g
            cs = list(g.coords)[::-1]   # 반대 방향이면 좌표 뒤집기
        cs = [(lat, lon) for lon, lat in cs]
        pts.extend(cs if not pts else cs[1:])
    return pts

COLORS = {"최단": "#14201B", "숲길": "#1A6B4A", "가로수": "#A85D12", "강변": "#2F6690"}
m = folium.Map(location=[37.55, 126.99], zoom_start=12, tiles="OpenStreetMap")
for nm, la1, lo1, la2, lo2, _ in TESTS:
    a, b = nn(la1, lo1), nn(la2, lo2)
    fg = folium.FeatureGroup(name=nm)
    for lab, pref in [("최단", {}), ("숲길", {"fun": 1}), ("가로수", {"tree": 1}), ("강변", {"water": 1})]:
        p = route(a, b, {}) if not pref else route_capped(a, b, pref)
        folium.PolyLine(path_coords(p), color=COLORS[lab], weight=5 if lab == "최단" else 3,
                        opacity=0.8, tooltip=f"{nm} · {lab} · {km(p):.1f}km").add_to(fg)
    folium.Marker([la1, lo1], tooltip=f"{nm} 출발").add_to(fg)
    folium.Marker([la2, lo2], tooltip=f"{nm} 도착", icon=folium.Icon(color="red")).add_to(fg)
    fg.add_to(m)
folium.LayerControl(collapsed=False).add_to(m)
m.save(os.path.join(BASE, "route_check.html"))
print("지도 저장: route_check.html")

# ---------- 골목 페널티 효과 검사 ----------
AW = 5.0      # 골목 페널티 세기 (0.5 ~ 2.0으로 바꿔가며 비교)

def alley_pen(d):
    if d["rank"] == 1:
        return 0.1 if d["spd"] else 0.5      # 등급 1 + 속도 실측 없음이 가장 강한 골목
    return 0.05 if d["rank"] == 2 else 0.0

ALLEY = np.array([alley_pen(G.edges[e]) for e in EL])

def stat(p, key=None):
    """key 없으면 골목 비율(%), 있으면 그 점수의 길이 가중 평균"""
    pair = list(zip(p, p[1:]))
    tot = sum(G[x][y]["length"] for x, y in pair)
    if key is None:
        al = sum(G[x][y]["length"] for x, y in pair
                 if G[x][y]["rank"] == 1 and not G[x][y]["spd"])
        return al / tot * 100
    return sum(G[x][y][key] * G[x][y]["length"] for x, y in pair) / tot

REL = 0.5     # 선호 대비 골목 페널티 비율 (0.3 ~ 1.0으로 비교)

def route_w(a, b, pref, aw):
    k = sum(pref.values()) if pref else 0.0
    pen = (aw + REL * k) * ALLEY if aw > 0 else np.zeros(len(LEN))
    for key, w in pref.items():
        pen = pen + w * (1 - FEAT[key])
    for e, c in zip(EL, LEN * (1 + pen)):
        G.edges[e]["cost"] = c
    return nx.bidirectional_dijkstra(G, a, b, weight="cost")[1]

def capped_w(a, b, key, aw, iters=4):
    base = km(route_w(a, b, {}, 0))          # 우회 기준은 순수 최단
    lo, hi, best = 0.0, 50.0, None
    for _ in range(iters):
        k = (lo + hi) / 2
        p = route_w(a, b, {key: k}, aw)
        if km(p) / base - 1 <= 0.30:
            best, lo = p, k
        else:
            hi = k
    return (best or route_w(a, b, {}, 0)), base

CHK = [("곡선길", "curve"), ("안 막히는 길", "smooth"), ("숲길", "fun")]
print(f"\n[골목 페널티 효과]  AW={AW}  (골목 = 등급 1 + 속도 실측 없음, 거리 기준)")
rows = []
for nm, la1, lo1, la2, lo2, _ in TESTS:
    a, b = nn(la1, lo1), nn(la2, lo2)
    for lab, key in CHK:
        p0, base = capped_w(a, b, key, 0)
        p1, _    = capped_w(a, b, key, AW)
        r = dict(구간=nm, 유형=lab,
                 골목전=stat(p0), 골목후=stat(p1),
                 거리전=km(p0), 거리후=km(p1), 우회=(km(p1) / base - 1) * 100,
                 지표전=stat(p0, key), 지표후=stat(p1, key))
        rows.append(r)
        print(f"  {nm:12s} {lab:7s} 골목 {r['골목전']:4.0f}% → {r['골목후']:4.0f}%  "
              f"거리 {r['거리전']:5.1f} → {r['거리후']:5.1f}km (우회 {r['우회']:+3.0f}%)  "
              f"{key} {r['지표전']:.2f} → {r['지표후']:.2f}")

df = pd.DataFrame(rows)
print("\n[요약]")
for lab, g in df.groupby("유형"):
    print(f"  {lab:7s} 골목 평균 {g['골목전'].mean():4.1f}% → {g['골목후'].mean():4.1f}%  "
          f"지표 평균 {g['지표전'].mean():.2f} → {g['지표후'].mean():.2f}  "
          f"우회 평균 {g['우회'].mean():+.0f}%")
print(f"\n(소요 {time.time()-t0:.0f}초)")
