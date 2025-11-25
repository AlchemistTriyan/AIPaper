import pdfplumber
import re
from itertools import combinations
from collections import Counter
import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
from textwrap import fill
import math


pdf_path = "Abstracts of Each Paper - Google Docs.pdf" 
full_text = ""

with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        text = page.extract_text()
        if text:
            full_text += "\n" + text

full_text = full_text.replace("\xa0", " ").strip()

words = full_text.split()
approx_size = 350 
abstracts = [' '.join(words[i:i+approx_size]) for i in range(0, len(words), approx_size)]
print(f"Extracted {len(abstracts)} chunks.\n")


stopwords = {
    'the','and','to','of','a','in','is','for','that','on','with','as','are','be','this','by','an','or','from',
    'we','which','will','their','it','its','these','at','were','was','have','has','but','they','not','can','also',
    'such','may','more','than','into','between','about','other','both','within','per','using','use','used','being',
    'i','ii','iii','iv','v','however','there','therefore','thus','our','us','them','how','what','when','where'
}

def tokenize(text):
    tokens = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
    return [t for t in tokens if t not in stopwords]

def make_ngrams(tokens, n):
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def clean_phrase(p):
    """ Remove phrases with repetition or stopword edges """
    parts = p.split()
    if len(parts) != len(set(parts)):
        return None
    if parts[0] in stopwords or parts[-1] in stopwords:
        return None
    return p

keywords_per_doc = []

for abs_text in abstracts:
    tokens = tokenize(abs_text)
    unigrams = tokens
    bigrams = [clean_phrase(b) for b in make_ngrams(tokens, 2)]
    trigrams = [clean_phrase(t) for t in make_ngrams(tokens, 3)]
    bigrams = [b for b in bigrams if b]
    trigrams = [t for t in trigrams if t]
    keywords = unigrams + bigrams + trigrams
    keywords_per_doc.append(keywords)

normalize = {
    "ai": "artificial intelligence",
    "artificial": "artificial intelligence",
    "intelligence": "artificial intelligence",
    "technologies": "technology",
    "businesses": "business",
}

def normalize_term(term):
    parts = term.split()
    if len(parts) > 1:
        return term
    return normalize.get(term, term)

unwanted_tokens = {"ai", "intelligence"}

keywords_per_doc = [
    [k for k in [normalize_term(k) for k in doc] if not any(tok in unwanted_tokens for tok in k.split())]
    for doc in keywords_per_doc
]

all_keywords = [kw for doc in keywords_per_doc for kw in doc]
counts = Counter(all_keywords)

top_keywords = {kw for kw, c in counts.most_common(30) if c >= 3}

print("Top selected keywords:", top_keywords, "\n")

pair_counts = Counter()

for doc in keywords_per_doc:
    filtered = [kw for kw in set(doc) if kw in top_keywords]
    for a, b in combinations(sorted(filtered), 2):
        pair_counts[(a, b)] += 1

G = nx.Graph()
EDGE_THRESHOLD = 2 

for (a, b), w in pair_counts.items():
    if w >= EDGE_THRESHOLD:
        G.add_edge(a, b, weight=w)

print(f"Graph nodes: {len(G.nodes())}, edges: {len(G.edges())}")

if len(G.nodes()) > 0:
    communities = list(greedy_modularity_communities(G))
    community_map = {}
    for i, comm in enumerate(communities):
        for node in comm:
            community_map[node] = i

    node_community_ids = [community_map[n] for n in G.nodes()]
else:
    node_community_ids = []


nodes_list = list(G.nodes())
degree_dict = dict(G.degree(nodes_list))
def wrap_label(label, degree, width=14):
    wrapped = fill(label, width=width)
    return f"{wrapped}\n({degree})"

labels = {n: wrap_label(n, degree_dict.get(n, 0)) for n in nodes_list}

n = max(1, len(nodes_list))
k_val = 12 * math.sqrt(n) / 4.0 
pos = nx.spring_layout(G, k=k_val, iterations=300, seed=42)

node_sizes = []
for nname in nodes_list:
    deg = degree_dict.get(nname, 0)
    size = 140 + 205 * deg
    node_sizes.append(size)

edge_widths = [0.6 * G[u][v]['weight'] for u, v in G.edges()]

node_colors = ["#1f3b73" for _ in nodes_list]

plt.figure(figsize=(13, 11))
ax = plt.gca()
ax.set_facecolor("white")


nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.7, edge_color="gray", ax=ax)

nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.9, ax=ax)

for i, node in enumerate(nodes_list):
    x, y = pos[node]
    lbl = labels[node]
    node_color = node_colors[i]
    plt.text(
        x, y,
        lbl,
        horizontalalignment='center',
        verticalalignment='center',
        fontsize=10,
        color='white',  
        wrap=True,
        bbox=dict(facecolor="white", edgecolor='none', boxstyle='round,pad=0.4', alpha=0)
    )


plt.title("Keyword Co-Occurrence Network", fontsize=16)
plt.axis("off")
plt.tight_layout()
plt.show()