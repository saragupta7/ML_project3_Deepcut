import numpy as np
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("future.infer_string", False)
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

NEW = "new_individual"
NOVEL_RATE = 0.311
SEEDS = [0, 1, 2]

VPS = ["left", "right", "front", "back", "frontleft", "frontright",
       "backleft", "backright", "up", "down", "unknown"]
_ADJ = {
    "left": {"frontleft", "backleft"}, "right": {"frontright", "backright"},
    "front": {"frontleft", "frontright"}, "back": {"backleft", "backright"},
    "frontleft": {"left", "front"}, "frontright": {"right", "front"},
    "backleft": {"left", "back"}, "backright": {"right", "back"},
    "up": set(), "down": set(),
}
COMPAT = {v: {v} | _ADJ[v] for v in _ADJ}


def compatible(a, b):
    if a == "unknown" or b == "unknown":
        return True
    return b in COMPAT[a]


def load(path):
    tr = pd.read_csv(f"{path}/train.csv")
    te = pd.read_csv(f"{path}/test.csv")
    X = np.load(f"{path}/miewid_features.npy")
    ids = pd.read_csv(f"{path}/miewid_ids.csv")["id"].values
    row = {k: i for i, k in enumerate(ids)}
    for d in (tr, te):
        d["viewpoint"] = d["viewpoint"].fillna("unknown")
        d["row"] = d["id"].map(row)
    return tr, te, X


def open_set_split(train, novel_rate=NOVEL_RATE, seed=0, query_frac=0.2):
    rng = np.random.default_rng(seed)
    counts = train["identity"].value_counts()
    ids = np.array(counts.index, dtype=object)
    rng.shuffle(ids)
    n_img = len(train)
    novel, tot = [], 0
    target = novel_rate * query_frac * n_img / (1 - novel_rate) * 1.5
    for i in ids:
        if tot >= target:
            break
        novel.append(i)
        tot += counts[i]
    novel = set(novel)
    is_novel = train["identity"].isin(novel).values
    q_known = []
    for ident, idx in train[~is_novel].groupby("identity").groups.items():
        idx = np.array(idx)
        if len(idx) < 2:
            continue
        k = max(1, int(round(query_frac * len(idx))))
        k = min(k, len(idx) - 1)
        q_known.extend(rng.choice(idx, k, replace=False))
    q_known = np.array(q_known)
    n_novel_q = int(round(len(q_known) * novel_rate / (1 - novel_rate)))
    novel_idx = np.where(is_novel)[0]
    q_novel = rng.choice(novel_idx, min(n_novel_q, len(novel_idx)), replace=False)
    gal_mask = ~is_novel
    gal_mask[q_known] = False
    gallery = train[gal_mask].reset_index(drop=True)
    query = pd.concat([train.loc[q_known], train.iloc[q_novel]]).reset_index(drop=True)
    query["truth"] = np.where(query["identity"].isin(set(gallery["identity"])), query["identity"], NEW)
    return gallery, query


class Embedder:
    def __init__(self, metric=True, n_pca=768):
        self.metric, self.n_pca = metric, n_pca

    @staticmethod
    def _l2(Z):
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    def fit(self, Xg, yg):
        Z = self._l2(Xg)
        if self.metric:
            self.pca = PCA(n_components=self.n_pca, whiten=True, random_state=0).fit(Z)
            self.lda = LinearDiscriminantAnalysis(solver="svd").fit(self.pca.transform(Z), yg)
        return self

    def transform(self, X):
        Z = self._l2(X)
        if self.metric:
            Z = self._l2(self.lda.transform(self.pca.transform(Z)))
        return Z


def identity_scores(S, gal, species_q, r):
    gid = gal["identity"].values
    gsp = gal["species"].values
    uids, inv = np.unique(gid, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(uids))]
    nQ, nI = S.shape[0], len(uids)
    mx = np.full((nQ, nI), -np.inf, dtype=np.float32)
    tr = np.full((nQ, nI), -np.inf, dtype=np.float32)
    arg = np.zeros((nQ, nI), dtype=np.int64)
    id_sp = np.array([gsp[g[0]] for g in groups])
    gsize = np.array([len(g) for g in groups])
    for k, g in enumerate(groups):
        sub = S[:, g]
        a = sub.argmax(1)
        mx[:, k] = sub[np.arange(nQ), a]
        arg[:, k] = g[a]
        rr = min(r, len(g))
        if rr == 1:
            tr[:, k] = mx[:, k]
        else:
            tr[:, k] = -np.partition(-sub, rr - 1, axis=1)[:, :rr].mean(1)
    wrong = species_q[:, None] != id_sp[None, :]
    mx[wrong] = -np.inf
    tr[wrong] = -np.inf
    return uids, mx, tr, arg, gsize


class V2CalibratedVerifier:
    """metric: PCA-whiten+LDA ; r: top-r aggregation (r=1 == max) ; verifier: LR P(same)."""

    def __init__(self, metric=True, r=3, verifier=True, K=10, n_pca=768, n_inner=3, norm="odds", order_by=None, split="enc", platt=True):
        self.metric, self.r, self.verifier = metric, r, verifier
        self.order_by = order_by or ("topr" if r > 1 else "max")
        self.split = split
        self.platt = platt
        self.K, self.n_pca, self.n_inner, self.norm = K, n_pca, n_inner, norm

    def _raw(self, gal, qry):
        emb = Embedder(self.metric, self.n_pca).fit(self.X[gal["row"].values], gal["identity"].values)
        S = emb.transform(self.X[qry["row"].values]) @ emb.transform(self.X[gal["row"].values]).T
        uids, mx, tr, arg, gsize = identity_scores(S, gal, qry["species"].values, self.r)
        score = tr if self.order_by == "topr" else mx
        order = np.argsort(-score, axis=1)[:, : self.K]
        return dict(uids=uids, mx=mx, tr=tr, score=score, arg=arg, gsize=gsize, order=order,
                    gvp=gal["viewpoint"].values, gid=gal["identity"].values, qvp=qry["viewpoint"].values,
                    qsp=qry["species"].values)

    def _features(self, R):
        nQ, K = R["order"].shape
        rows = np.arange(nQ)[:, None]
        o = R["order"]
        sc = R["score"][rows, o]
        mx = R["mx"][rows, o]
        tr = R["tr"][rows, o]
        sc_next = np.concatenate([sc[:, 1:], sc[:, -1:]], 1)
        s1, s2 = sc[:, :1], sc[:, 1:2]
        bestimg = R["arg"][rows, o]
        bvp = R["gvp"][bestimg]
        gs = R["gsize"][o]
        compat = np.zeros((nQ, K))
        id2vps = {}
        for g, v in zip(R["gid"], R["gvp"]):
            id2vps.setdefault(g, set()).add(v)
        for i in range(nQ):
            for j in range(K):
                compat[i, j] = any(compatible(R["qvp"][i], v) for v in id2vps[R["uids"][o[i, j]]])
        qvp1 = np.stack([(R["qvp"] == v) for v in VPS], 1).astype(float)
        F = [mx, tr, np.tile(np.arange(K), (nQ, 1)), sc - sc_next,
             np.broadcast_to(s1 - s2, (nQ, K)), np.log1p(gs), compat,
             np.broadcast_to(s1 / np.clip(np.abs(s2), 1e-3, None), (nQ, K)), s1 - sc,
             (bvp == R["qvp"][:, None]).astype(float),
             np.broadcast_to((R["qsp"] == "leopard")[:, None], (nQ, K)).astype(float)]
        F = np.stack([np.asarray(f, dtype=float) for f in F], 2)
        Fq = np.repeat(qvp1[:, None, :], K, 1)
        Fb = np.stack([(bvp == v) for v in VPS], 2).astype(float)
        F = np.concatenate([F, Fq, Fb], 2)
        F[~np.isfinite(F)] = 0
        return F

    def fit(self, gal, X):
        """gal: catalogue rows (with 'row' index into X). Verifier/threshold trained on
        inner open-set splits of the catalogue only, embedding refit inside each inner split."""
        self.gal, self.X = gal.reset_index(drop=True), X
        Fs, Ys, tops, news = [], [], [], []
        for s in range(self.n_inner):
            split_fn = open_set_split_enc if self.split == "enc" else open_set_split
            ig, iq = split_fn(self.gal, NOVEL_RATE, seed=1000 + s)
            R = self._raw(ig, iq)
            cand = R["uids"][R["order"]]
            F = self._features(R)
            Fs.append(F.reshape(-1, F.shape[2]))
            Ys.append((cand == iq["truth"].values[:, None]).astype(int).ravel())
            tops.append(R["score"][np.arange(len(iq)), R["order"][:, 0]])
            news.append(iq["truth"].values == NEW)
        self.F_train, self.Y_train = np.concatenate(Fs), np.concatenate(Ys)
        if self.verifier:
            self.clf = self._new_lr().fit(self.F_train, self.Y_train)
            if self.platt:
                Zs, Ns = [], []
                for s in range(self.n_inner):
                    rest = [k for k in range(self.n_inner) if k != s]
                    lr = self._new_lr().fit(np.concatenate([Fs[k] for k in rest]), np.concatenate([Ys[k] for k in rest]))
                    P = lr.predict_proba(Fs[s])[:, 1].reshape(-1, self.K)
                    Zs.append(self._platt_feats(*self._normalise(P)))
                    Ns.append(news[s].astype(int))
                self.platt_lr = LogisticRegression(C=1.0, max_iter=5000).fit(np.concatenate(Zs), np.concatenate(Ns))
        else:
            self.tau = self._tune_tau(np.concatenate(tops), np.concatenate(news))
        return self

    @staticmethod
    def _new_lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

    @staticmethod
    def _logit(x):
        x = np.clip(x, 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))

    def _platt_feats(self, q, p):
        return np.stack([self._logit(p), self._logit(q[:, 0] / np.maximum(q.sum(1), 1e-9))], 1)

    def _normalise(self, P):
        if self.norm == "odds":
            od = P / np.clip(1 - P, 1e-6, None)
            Z = 1 + od.sum(1, keepdims=True)
            return od / Z, 1 / Z[:, 0]
        tot = P.sum(1, keepdims=True)
        return P / np.maximum(tot, 1), np.clip(1 - tot[:, 0], 0, None)

    def _tune_tau(self, top, isnew):
        best, bt = -1, 0
        for t in np.quantile(top, np.linspace(0.02, 0.98, 97)):
            m = np.where(isnew, np.where(top < t, 1.0, 0.2), np.where(top < t, 0.5, 1.0))
            v = m.mean()
            if v > best:
                best, bt = v, t
        return bt

    def scores(self, qry):
        R = self._raw(self.gal, qry)
        cand = R["uids"][R["order"]]
        if not self.verifier:
            return cand, R["score"][np.arange(len(qry))[:, None], R["order"]], None, R
        F = self._features(R)
        P = self.clf.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(F.shape[:2])
        q, p = self._normalise(P)
        p_raw = p
        if self.platt:
            p = self.platt_lr.predict_proba(self._platt_feats(q, p))[:, 1]
            q = q / np.maximum(q.sum(1, keepdims=True), 1e-12) * (1 - p)[:, None]
        R = dict(R, p_raw=p_raw)
        return cand, q, p, dict(R, P=P)

    def rank(self, qry, k=5):
        cand, q, p, R = self.scores(qry)
        out = []
        for i in range(len(qry)):
            if p is None:
                labs = list(cand[i, :4])
                labs.insert(0 if q[i, 0] < self.tau else 4, NEW)
            else:
                items = list(zip(q[i], cand[i])) + [(p[i], NEW)]
                items.sort(key=lambda t: -t[0])
                labs = [l for _, l in items]
            out.append(labs[:k])
        return out, (cand, q, p, R)


def map5(preds, truth):
    s = 0.0
    for p, t in zip(preds, truth):
        for k, l in enumerate(p[:5]):
            if l == t:
                s += 1 / (k + 1)
                break
    return s / len(truth)


def ap_each(preds, truth):
    out = np.zeros(len(truth))
    for i, (p, t) in enumerate(zip(preds, truth)):
        for k, l in enumerate(p[:5]):
            if l == t:
                out[i] = 1 / (k + 1)
                break
    return out


def error_breakdown(preds, truth):
    c = dict.fromkeys(["correct@1", "correct@2-5", "known->new", "novel->known", "known->wrong-known"], 0)
    for p, t in zip(preds, truth):
        if p[0] == t:
            c["correct@1"] += 1
        elif t in p:
            c["correct@2-5"] += 1
        elif t != NEW and p[0] == NEW:
            c["known->new"] += 1
        elif t == NEW:
            c["novel->known"] += 1
        else:
            c["known->wrong-known"] += 1
    n = len(truth)
    return {k: v / n for k, v in c.items()}


def encounter_groups(train, X, thr=0.85):
    """Pseudo-encounters: single-linkage clustering of each identity's images on raw cosine;
    images joined by a chain of cos > thr are treated as one sighting (burst shots)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = X[train["row"].values]
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    enc = np.empty(len(train), dtype=object)
    for ident, idx in train.groupby("identity").indices.items():
        if len(idx) == 1:
            enc[idx] = f"{ident}_0"
            continue
        D = np.clip(1 - Z[idx] @ Z[idx].T, 0, 2)
        iu = np.triu_indices(len(idx), 1)
        lab = fcluster(linkage(D[iu], "single"), t=1 - thr, criterion="distance")
        enc[idx] = [f"{ident}_{l}" for l in lab]
    return enc


def open_set_split_enc(train, novel_rate=NOVEL_RATE, seed=0, query_frac=0.2):
    """Same as open_set_split but known queries are whole pseudo-encounters, so a query never
    has its own burst-shot twin in the gallery. Requires train['encounter']."""
    rng = np.random.default_rng(seed)
    counts = train["identity"].value_counts()
    ids = np.array(counts.index, dtype=object)
    rng.shuffle(ids)
    target = novel_rate * query_frac * len(train) / (1 - novel_rate) * 1.5
    novel, tot = [], 0
    for i in ids:
        if tot >= target:
            break
        novel.append(i)
        tot += counts[i]
    is_novel = train["identity"].isin(set(novel)).values
    q_known = []
    for ident, idx in train[~is_novel].groupby("identity").indices.items():
        idx = np.where(~is_novel)[0][idx]
        encs = train["encounter"].values[idx]
        ue = np.unique(encs)
        if len(ue) < 2:
            continue
        k = min(max(1, int(round(query_frac * len(ue)))), len(ue) - 1)
        for e in rng.choice(ue, k, replace=False):
            q_known.extend(idx[encs == e])
    q_known = np.array(q_known)
    n_novel_q = int(round(len(q_known) * novel_rate / (1 - novel_rate)))
    novel_idx = np.where(is_novel)[0]
    q_novel = rng.choice(novel_idx, min(n_novel_q, len(novel_idx)), replace=False)
    gal_mask = ~is_novel
    gal_mask[q_known] = False
    gallery = train[gal_mask].reset_index(drop=True)
    query = pd.concat([train.iloc[q_known], train.iloc[q_novel]]).reset_index(drop=True)
    query["truth"] = np.where(query["identity"].isin(set(gallery["identity"])), query["identity"], NEW)
    return gallery, query
