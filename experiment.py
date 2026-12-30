import json, random, collections
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.cluster import pair_confusion_matrix

random.seed(42)
d = json.load(open("C:\\Users\\prodn\\Downloads\\snf_pubs_grants_raw.json", encoding="utf-8"))   # укажите имя вашего файла


def text(doc, name):
    """Склеивает заглавие, аннотацию, ключевые слова и соавторов (кроме самого автора блока)."""
    co = [a["name"] for a in doc.get("authors", []) if a["name"] != name]
    return " ".join([doc.get("title", ""), doc.get("abstract", ""),
                     " ".join(doc.get("keywords", [])), " ".join(co)])


# 1. Блоки: имя -> [(id документа, id автора)]
blocks = collections.defaultdict(list)
for doc_id, doc in d.items():
    for a in doc.get("authors", []):
        blocks[a["name"]].append((doc_id, a["id"]))
blocks = {n: v for n, v in blocks.items()
          if len({i for _, i in v}) > 1 and len(v) >= 4}
print("блоков после фильтра:", len(blocks))

# 2. Разбиение блоков на train (подбор порога) и test (итоговая оценка), без пересечений
names = sorted(blocks)
random.shuffle(names)
train, test = names[:100], names[100:200]

# 3. tf-idf, обученный на всём корпусе
tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True)
X_all = tfidf.fit_transform([text(doc, "") for doc in d.values()])
empty = int((np.asarray(X_all.sum(axis=1)).ravel() == 0).sum())
print("документов с нулевым вектором:", empty, "из", len(d))

# 4. Векторы блоков считаем один раз; документы с нулевым вектором отбрасываем
cache = {}
for n in train + test:
    docs, ids = zip(*blocks[n])
    X = tfidf.transform([text(d[x], n) for x in docs])
    keep = np.asarray(X.sum(axis=1)).ravel() > 0
    ids = [i for i, k in zip(ids, keep) if k]
    if len(ids) >= 2 and len(set(ids)) >= 2:
        cache[n] = (X[keep].toarray(), ids)
print("блоков в train после очистки:", sum(n in cache for n in train),
      "| в test:", sum(n in cache for n in test))


def pair_f1(y_true, y_pred):
    """Попарные precision, recall, F1 (как в статье)."""
    (tn, fp), (fn, tp) = pair_confusion_matrix(y_true, y_pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(block_names, thr):
    res = []
    for n in block_names:
        if n not in cache:
            continue
        X, ids = cache[n]
        pred = AgglomerativeClustering(
            n_clusters=None, distance_threshold=thr,
            metric="cosine", linkage="average").fit_predict(X)
        res.append(pair_f1(ids, pred))
    if not res:
        return np.array([np.nan] * 3)
    return np.mean(res, axis=0)   # precision, recall, F1


# 5. Порог подбираем только по train, test смотрим один раз
grid = [0.5, 0.6, 0.7, 0.8, 0.9]
scores = {t: evaluate(train, t) for t in grid}
for t, s in scores.items():
    print(f"порог {t}: train P={s[0]:.3f} R={s[1]:.3f} F1={s[2]:.3f}")
best = max(grid, key=lambda t: scores[t][2])
print("лучший порог (по train):", best)

p, r, f = evaluate(test, best)
print(f"TEST: precision={p:.3f} recall={r:.3f} F1={f:.3f}")