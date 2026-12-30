import json, random, collections
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.cluster import pair_confusion_matrix

FILE = "snf_pubs_grants_raw.json"              
SEEDS = [42, 43]                       # два запуска с разными разбиениями
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
N_TRAIN, N_TEST = 100, 100

d = json.load(open(FILE, encoding="utf-8"))


def text(doc, name):
    """Заглавие, аннотация, ключевые слова и соавторы (кроме самого автора блока)."""
    co = [a["name"] for a in doc.get("authors", []) if a["name"] != name]
    return " ".join([doc.get("title", ""), doc.get("abstract", ""),
                     " ".join(doc.get("keywords", [])), " ".join(co)])


# Блоки: имя -> [(id документа, id автора)]; >1 id и не меньше 4 документов
blocks = collections.defaultdict(list)
for doc_id, doc in d.items():
    for a in doc.get("authors", []):
        blocks[a["name"]].append((doc_id, a["id"]))
blocks = {n: v for n, v in blocks.items()
          if len({i for _, i in v}) > 1 and len(v) >= 4}
print("блоков после фильтра:", len(blocks))

# tf-idf на всём корпусе
tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True)
X_all = tfidf.fit_transform([text(doc, "") for doc in d.values()])
empty = int((np.asarray(X_all.sum(axis=1)).ravel() == 0).sum())
print("документов с нулевым вектором:", empty, "из", len(d))

_cache = {}


def get_block(n):
    """Векторы блока (считаются один раз); None, если блок непригоден."""
    if n not in _cache:
        docs, ids = zip(*blocks[n])
        X = tfidf.transform([text(d[x], n) for x in docs])
        keep = np.asarray(X.sum(axis=1)).ravel() > 0   # убираем нулевые векторы
        ids = [i for i, k in zip(ids, keep) if k]
        if len(ids) >= 2 and len(set(ids)) >= 2:
            _cache[n] = (X[keep].toarray(), ids)
        else:
            _cache[n] = None
    return _cache[n]


def pair_f1(y_true, y_pred):
    """Попарные precision, recall, F1."""
    (tn, fp), (fn, tp) = pair_confusion_matrix(y_true, y_pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(block_names, thr):
    res = []
    for n in block_names:
        X, ids = get_block(n)
        pred = AgglomerativeClustering(
            n_clusters=None, distance_threshold=thr,
            metric="cosine", linkage="average").fit_predict(X)
        res.append(pair_f1(ids, pred))
    return np.mean(res, axis=0)   # precision, recall, F1


def run(seed):
    rng = random.Random(seed)
    names = sorted(blocks)
    rng.shuffle(names)
    valid = []                      # берём первые пригодные блоки
    for n in names:
        if get_block(n) is not None:
            valid.append(n)
        if len(valid) == N_TRAIN + N_TEST:
            break
    train, test = valid[:N_TRAIN], valid[N_TRAIN:]
    print(f"\n=== seed {seed}: train {len(train)}, test {len(test)} ===")

    scores = {t: evaluate(train, t) for t in GRID}
    for t, s in scores.items():
        print(f"порог {t}: train P={s[0]:.3f} R={s[1]:.3f} F1={s[2]:.3f}")
    best = max(GRID, key=lambda t: scores[t][2])
    print("лучший порог (по train):", best)

    p, r, f = evaluate(test, best)
    print(f"TEST: precision={p:.3f} recall={r:.3f} F1={f:.3f}")
    return best, p, r, f


results = [run(s) for s in SEEDS]

print("\n=== ИТОГ ===")
for s, (best, p, r, f) in zip(SEEDS, results):
    print(f"seed {s}: порог {best}, test P={p:.3f} R={r:.3f} F1={f:.3f}")
arr = np.array([x[1:] for x in results])
print(f"среднее по запускам: P={arr[:,0].mean():.3f} "
      f"R={arr[:,1].mean():.3f} F1={arr[:,2].mean():.3f}")