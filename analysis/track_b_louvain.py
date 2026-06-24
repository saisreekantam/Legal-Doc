"""
Track B — Peer Similarity Network + Louvain Community Detection
Compares MALDCA-derived communities to Wang et al. (2025) Table A2.
"""
import json, sys
from pathlib import Path
from collections import defaultdict

import networkx as nx
import community as community_louvain  # python-louvain
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DATA = Path("/tmp/v28_final_results.json")
OUT  = Path("/Users/sreekantamsaivenkat/Desktop/udrp-ndrp-analysis/analysis")

with open(DATA) as f:
    pairs = json.load(f)

# ── Build weighted graph (UDRP excluded — it's the reference, not a peer) ──
G = nx.Graph()
for p in pairs:
    c1, c2 = p["country1"], p["country2"]
    if "UDRP" in (c1, c2):
        continue
    mdcs = p["mdcs_result"]["mdcs"]
    G.add_edge(c1, c2, weight=mdcs)

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ── Louvain detection ──
partition = community_louvain.best_partition(G, weight="weight", random_state=42)
modularity = community_louvain.modularity(partition, G, weight="weight")

communities = defaultdict(list)
for country, comm in partition.items():
    communities[comm].append(country)

print(f"\nLouvain modularity Q = {modularity:.4f}")
print(f"Number of communities: {len(communities)}")
for cid, members in sorted(communities.items(), key=lambda x: -len(x[1])):
    print(f"\n  Community {cid+1} ({len(members)} members):")
    for m in sorted(members):
        print(f"    {m}")

# ── Wang Table A2 communities (26 countries, no UDRP) ──
WANG_COMM = {
    "Angola":1,"Australia":1,"China":1,"HongKong":1,"India":1,"Ireland":1,
    "Israel":1,"Malaysia":1,"Mexico":1,"Netherlands":1,"SaudiArabia":1,
    "Serbia":1,"SouthAfrica":1,"Taiwan":1,"UAE":1,"UK":1,"USA":1,"Vietnam":1,
    "Algeria":2,"Belgium":2,"Cameroon":2,"Canada":2,"Dominica":2,"Estonia":2,
    "Finland":2,"Iceland":2,"Italy":2,"Kazakhstan":2,"Kuwait":2,"Slovenia":2,
    "Switzerland":2,
}

# ── Agreement analysis ──
overlap_countries = [c for c in G.nodes() if c in WANG_COMM]
print(f"\n── Wang vs MALDCA Comparison ({len(overlap_countries)} overlapping countries) ──")

# Relabel MALDCA communities to best-match Wang communities
# Find majority-vote alignment
from collections import Counter
for maldca_cid, members in sorted(communities.items()):
    wang_votes = Counter(WANG_COMM.get(m) for m in members if m in WANG_COMM)
    print(f"  MALDCA C{maldca_cid+1} → Wang votes: {dict(wang_votes)}")

print("\nCountry-level comparison:")
agreements = 0
disagreements = []
for c in overlap_countries:
    maldca_c = partition[c]
    wang_c   = WANG_COMM[c]
    print(f"  {c:20} MALDCA=C{maldca_c+1}  Wang=C{wang_c}")

# ── Visualisation ──
fig, ax = plt.subplots(figsize=(14, 10))
pos = nx.spring_layout(G, weight="weight", seed=42, k=2.5)

# Color by MALDCA community
cmap = plt.cm.Set2
node_colors = [cmap(partition[n] / max(partition.values())) for n in G.nodes()]

# Edge width by MDCS weight
edges = G.edges(data=True)
weights = [d["weight"] for _, _, d in edges]
edge_widths = [w * 3 for w in weights]

nx.draw_networkx_edges(G, pos, alpha=0.3, width=edge_widths,
                       edge_color=weights, edge_cmap=plt.cm.YlOrRd, ax=ax)
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600,
                       alpha=0.9, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=7, font_weight="bold", ax=ax)

ax.set_title(f"MALDCA Peer Similarity Network — Louvain Communities (Q={modularity:.3f})\n"
             f"{G.number_of_nodes()} NDRPs, {G.number_of_edges()} pairs, weight=MDCS",
             fontsize=12)

# Legend
patches = [mpatches.Patch(color=cmap(i / max(partition.values())),
                           label=f"MALDCA Community {i+1} ({sum(1 for v in partition.values() if v==i)} countries)")
           for i in sorted(set(partition.values()))]
ax.legend(handles=patches, loc="upper left", fontsize=8)
ax.axis("off")

plt.tight_layout()
out_path = OUT / "track_b_louvain_network.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()

# ── Save JSON ──
result = {
    "modularity": modularity,
    "n_communities": len(communities),
    "communities": {str(k+1): sorted(v) for k, v in communities.items()},
    "partition": partition,
}
with open(OUT / "track_b_communities.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"Saved: {OUT / 'track_b_communities.json'}")
