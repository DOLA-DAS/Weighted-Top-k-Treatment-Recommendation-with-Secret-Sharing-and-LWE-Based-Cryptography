"""
================================================================
  Privacy-Preserving Treatment Recommendation System
  3-Party Additive Secret Sharing + LWE-Based Encryption
  Dataset: 100 Medical Records (embedded)
  Pure Python -- no libraries needed
================================================================
"""

import random, time

# ── Cryptographic Parameters ──────────────────────────────────
P_MOD       = 10007
Q_MOD       = 1 << 20      # 2^20 = 1,048,576
LWE_N       = 8
LWE_M       = 16
NOISE_BOUND = 1
DELTA       = Q_MOD // P_MOD   # 104

# ── Dataset (100 records embedded) ───────────────────────────
RECORDS = [
    {"id":1,  "symptoms":["hypertension","chest_pain"],     "disease":"Hypertension",  "treatment":"Amlodipine",    "effectiveness":6,  "safety":8,  "cost":2},
    {"id":2,  "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Pantoprazole",  "effectiveness":9,  "safety":5,  "cost":2},
    {"id":3,  "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Metformin",     "effectiveness":10, "safety":6,  "cost":8},
    {"id":4,  "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Sumatriptan",   "effectiveness":8,  "safety":7,  "cost":5},
    {"id":5,  "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Insulin",       "effectiveness":9,  "safety":8,  "cost":9},
    {"id":6,  "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Paracetamol",   "effectiveness":8,  "safety":8,  "cost":7},
    {"id":7,  "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Omeprazole",    "effectiveness":8,  "safety":7,  "cost":3},
    {"id":8,  "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Ranitidine",    "effectiveness":7,  "safety":6,  "cost":2},
    {"id":9,  "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Amoxicillin",   "effectiveness":9,  "safety":6,  "cost":4},
    {"id":10, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Lisinopril",    "effectiveness":7,  "safety":7,  "cost":3},
    {"id":11, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Aspirin",       "effectiveness":7,  "safety":6,  "cost":1},
    {"id":12, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Cetirizine",    "effectiveness":8,  "safety":8,  "cost":2},
    {"id":13, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":14, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Rizatriptan",   "effectiveness":9,  "safety":7,  "cost":6},
    {"id":15, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":16, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Azithromycin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":17, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Metoprolol",    "effectiveness":8,  "safety":7,  "cost":4},
    {"id":18, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Pantoprazole",  "effectiveness":9,  "safety":5,  "cost":2},
    {"id":19, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Glipizide",     "effectiveness":7,  "safety":6,  "cost":5},
    {"id":20, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Loratadine",    "effectiveness":7,  "safety":9,  "cost":2},
    {"id":21, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Naproxen",      "effectiveness":8,  "safety":6,  "cost":4},
    {"id":22, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Clopidogrel",   "effectiveness":8,  "safety":6,  "cost":5},
    {"id":23, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Topiramate",    "effectiveness":7,  "safety":6,  "cost":4},
    {"id":24, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Ciprofloxacin", "effectiveness":9,  "safety":6,  "cost":5},
    {"id":25, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Amlodipine",    "effectiveness":6,  "safety":8,  "cost":2},
    {"id":26, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Fexofenadine",  "effectiveness":8,  "safety":9,  "cost":3},
    {"id":27, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Diclofenac",    "effectiveness":8,  "safety":5,  "cost":3},
    {"id":28, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Paracetamol",   "effectiveness":8,  "safety":8,  "cost":7},
    {"id":29, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":30, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Metformin",     "effectiveness":10, "safety":6,  "cost":8},
    {"id":31, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Omeprazole",    "effectiveness":8,  "safety":7,  "cost":3},
    {"id":32, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Atorvastatin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":33, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Amoxicillin",   "effectiveness":9,  "safety":6,  "cost":4},
    {"id":34, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Sumatriptan",   "effectiveness":8,  "safety":7,  "cost":5},
    {"id":35, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Cetirizine",    "effectiveness":8,  "safety":8,  "cost":2},
    {"id":36, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":37, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":38, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Lisinopril",    "effectiveness":7,  "safety":7,  "cost":3},
    {"id":39, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":40, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":41, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Insulin",       "effectiveness":9,  "safety":8,  "cost":9},
    {"id":42, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Ranitidine",    "effectiveness":7,  "safety":6,  "cost":2},
    {"id":43, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Aspirin",       "effectiveness":7,  "safety":6,  "cost":1},
    {"id":44, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Azithromycin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":45, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Rizatriptan",   "effectiveness":9,  "safety":7,  "cost":6},
    {"id":46, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Loratadine",    "effectiveness":7,  "safety":9,  "cost":2},
    {"id":47, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Naproxen",      "effectiveness":8,  "safety":6,  "cost":4},
    {"id":48, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Metoprolol",    "effectiveness":8,  "safety":7,  "cost":4},
    {"id":49, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Pantoprazole",  "effectiveness":9,  "safety":5,  "cost":2},
    {"id":50, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Glipizide",     "effectiveness":7,  "safety":6,  "cost":5},
    {"id":51, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":52, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Clopidogrel",   "effectiveness":8,  "safety":6,  "cost":5},
    {"id":53, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Ciprofloxacin", "effectiveness":9,  "safety":6,  "cost":5},
    {"id":54, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Topiramate",    "effectiveness":7,  "safety":6,  "cost":4},
    {"id":55, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Fexofenadine",  "effectiveness":8,  "safety":9,  "cost":3},
    {"id":56, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Diclofenac",    "effectiveness":8,  "safety":5,  "cost":3},
    {"id":57, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Amlodipine",    "effectiveness":6,  "safety":8,  "cost":2},
    {"id":58, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Omeprazole",    "effectiveness":8,  "safety":7,  "cost":3},
    {"id":59, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":60, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Metformin",     "effectiveness":10, "safety":6,  "cost":8},
    {"id":61, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Atorvastatin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":62, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Amoxicillin",   "effectiveness":9,  "safety":6,  "cost":4},
    {"id":63, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Sumatriptan",   "effectiveness":8,  "safety":7,  "cost":5},
    {"id":64, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Cetirizine",    "effectiveness":8,  "safety":8,  "cost":2},
    {"id":65, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":66, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Lisinopril",    "effectiveness":7,  "safety":7,  "cost":3},
    {"id":67, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":68, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Ranitidine",    "effectiveness":7,  "safety":6,  "cost":2},
    {"id":69, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Insulin",       "effectiveness":9,  "safety":8,  "cost":9},
    {"id":70, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Aspirin",       "effectiveness":7,  "safety":6,  "cost":1},
    {"id":71, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Azithromycin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":72, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Rizatriptan",   "effectiveness":9,  "safety":7,  "cost":6},
    {"id":73, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Loratadine",    "effectiveness":7,  "safety":9,  "cost":2},
    {"id":74, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Naproxen",      "effectiveness":8,  "safety":6,  "cost":4},
    {"id":75, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Metoprolol",    "effectiveness":8,  "safety":7,  "cost":4},
    {"id":76, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Pantoprazole",  "effectiveness":9,  "safety":5,  "cost":2},
    {"id":77, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Glipizide",     "effectiveness":7,  "safety":6,  "cost":5},
    {"id":78, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Clopidogrel",   "effectiveness":8,  "safety":6,  "cost":5},
    {"id":79, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Ciprofloxacin", "effectiveness":9,  "safety":6,  "cost":5},
    {"id":80, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Topiramate",    "effectiveness":7,  "safety":6,  "cost":4},
    {"id":81, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Fexofenadine",  "effectiveness":8,  "safety":9,  "cost":3},
    {"id":82, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Diclofenac",    "effectiveness":8,  "safety":5,  "cost":3},
    {"id":83, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Amlodipine",    "effectiveness":6,  "safety":8,  "cost":2},
    {"id":84, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Omeprazole",    "effectiveness":8,  "safety":7,  "cost":3},
    {"id":85, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Metformin",     "effectiveness":10, "safety":6,  "cost":8},
    {"id":86, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Atorvastatin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":87, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Paracetamol",   "effectiveness":10, "safety":10, "cost":5},
    {"id":88, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Amoxicillin",   "effectiveness":9,  "safety":6,  "cost":4},
    {"id":89, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Sumatriptan",   "effectiveness":8,  "safety":7,  "cost":5},
    {"id":90, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Cetirizine",    "effectiveness":8,  "safety":8,  "cost":2},
    {"id":91, "symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Ibuprofen",     "effectiveness":7,  "safety":6,  "cost":3},
    {"id":92, "symptoms":["fever","headache"],               "disease":"Viral Fever",   "treatment":"Paracetamol",   "effectiveness":8,  "safety":8,  "cost":7},
    {"id":93, "symptoms":["hypertension","chest_pain"],      "disease":"Hypertension",  "treatment":"Lisinopril",    "effectiveness":7,  "safety":7,  "cost":3},
    {"id":94, "symptoms":["gastric","stomach_pain"],         "disease":"Gastric Ulcer", "treatment":"Ranitidine",    "effectiveness":7,  "safety":6,  "cost":2},
    {"id":95, "symptoms":["diabetes","frequent_urination"],  "disease":"Diabetes",      "treatment":"Insulin",       "effectiveness":9,  "safety":8,  "cost":9},
    {"id":96, "symptoms":["chest_pain","shortness_breath"],  "disease":"Heart Disease", "treatment":"Aspirin",       "effectiveness":7,  "safety":6,  "cost":1},
    {"id":97, "symptoms":["infection","high_temperature"],   "disease":"Infection",     "treatment":"Azithromycin",  "effectiveness":8,  "safety":7,  "cost":5},
    {"id":98, "symptoms":["migraine","nausea"],              "disease":"Migraine",      "treatment":"Rizatriptan",   "effectiveness":9,  "safety":7,  "cost":6},
    {"id":99, "symptoms":["skin_rash","itching"],            "disease":"Allergy",       "treatment":"Loratadine",    "effectiveness":7,  "safety":9,  "cost":2},
    {"id":100,"symptoms":["joint_pain","swelling"],          "disease":"Arthritis",     "treatment":"Naproxen",      "effectiveness":8,  "safety":6,  "cost":4},
]

ATTRS = ["effectiveness", "safety", "cost"]

# ═══════════════════════════════════════════════════════════════
# LAYER 1 — 3-Party Additive Secret Sharing
# ═══════════════════════════════════════════════════════════════
class SecretSharer:
    def __init__(self, p=P_MOD):
        self.p = p

    def share(self, secret):
        x1 = random.randint(0, self.p - 1)
        x2 = random.randint(0, self.p - 1)
        x3 = (secret - x1 - x2) % self.p
        return x1, x2, x3

    def reconstruct(self, x1, x2, x3):
        return (x1 + x2 + x3) % self.p

    def share_dict(self, d):
        return {a: self.share(d[a]) for a in d}


# ═══════════════════════════════════════════════════════════════
# LAYER 2 — LWE-Based Lattice Encryption
# ═══════════════════════════════════════════════════════════════
class LWEEncryptor:
    def __init__(self):
        self.n = LWE_N; self.q = Q_MOD
        self.B = NOISE_BOUND; self.m = LWE_M; self.d = DELTA
        self.pk, self.sk = self._keygen()

    def _rv(self, l):    return [random.randint(0, self.q-1) for _ in range(l)]
    def _rm(self, r, c): return [[random.randint(0, self.q-1) for _ in range(c)] for _ in range(r)]
    def _nv(self, l):    return [random.randint(-self.B, self.B) for _ in range(l)]
    def _mv(self, M, v): return [sum(M[r][j]*v[j] for j in range(len(v)))%self.q for r in range(len(M))]
    def _dot(self, a, b):return sum(a[i]*b[i] for i in range(len(a)))%self.q
    def _T(self, M):     return [[M[r][c] for r in range(len(M))] for c in range(len(M[0]))]

    def _keygen(self):
        s = self._rv(self.n); A = self._rm(self.m, self.n); e = self._nv(self.m)
        As = self._mv(A, s); b = [(As[i]+e[i])%self.q for i in range(self.m)]
        return {"A": A, "b": b}, s

    def encrypt(self, msg):
        A = self.pk["A"]; b = self.pk["b"]
        mt = (msg * self.d) % self.q
        r  = [random.randint(0, 1) for _ in range(self.m)]
        c1 = self._mv(self._T(A), r)
        c2 = (self._dot(b, r) + mt) % self.q
        return c1, c2

    def decrypt(self, c1, c2):
        v = (c2 - self._dot(self.sk, c1)) % self.q   # NO symmetric unwrap
        return round(v / self.d) % P_MOD


# ═══════════════════════════════════════════════════════════════
# MAIN SYSTEM
# ═══════════════════════════════════════════════════════════════
def run(user_symptoms, top_k=3, w_eff=0.50, w_safe=0.35, w_cost=0.15, seed=42):
    random.seed(seed)
    N = len(RECORDS)

    sharer  = SecretSharer()
    parties = [LWEEncryptor(), LWEEncryptor(), LWEEncryptor()]

    # Storage
    idx    = []                      # plaintext symptom index
    cloud  = [{} for _ in range(3)] # cloud[party][rid][attr] = (c1,c2)
    shares_store = {}
    orig_store   = {}

    # ── Phase 1: Ingest ───────────────────────────────────────
    t_share = 0.0; t_enc = 0.0; mem_bytes = 0

    for rec in RECORDS:
        rid   = rec["id"]
        attrs = {a: rec[a] for a in ATTRS}
        orig_store[rid] = attrs
        idx.append({"rid": rid, "symptoms": rec["symptoms"],
                    "disease": rec["disease"], "treatment": rec["treatment"]})

        t0 = time.time()
        sh = sharer.share_dict(attrs)
        t_share += time.time() - t0
        shares_store[rid] = sh

        for attr in ATTRS:
            sv_list = list(sh[attr])
            for pidx, (sv, enc) in enumerate(zip(sv_list, parties)):
                t0 = time.time()
                c1, c2 = enc.encrypt(sv)
                t_enc += time.time() - t0
                if rid not in cloud[pidx]:
                    cloud[pidx][rid] = {}
                cloud[pidx][rid][attr] = (c1, c2)
                mem_bytes += (LWE_N + 1) * 8

    # ── Phase 2: Filter ───────────────────────────────────────
    q_set   = {s.lower().strip() for s in user_symptoms}
    matched = [e["rid"] for e in idx
               if q_set & {s.lower().strip() for s in e["symptoms"]}]
    not_matched = [e["rid"] for e in idx if e["rid"] not in matched]

    # ── Phase 3: Selective Decrypt ────────────────────────────
    t_dec = 0.0; results = []

    for rid in matched:
        dec = {}
        for attr in ATTRS:
            recovered = []
            for pidx, enc in enumerate(parties):
                c1, c2 = cloud[pidx][rid][attr]
                t0 = time.time()
                sh_val = enc.decrypt(c1, c2)
                t_dec += time.time() - t0
                recovered.append(sh_val)
            dec[attr] = sharer.reconstruct(*recovered)
        info = next(e for e in idx if e["rid"] == rid)
        results.append({"rid": rid, "treatment": info["treatment"],
                        "disease": info["disease"],
                        "_shares": shares_store[rid], **dec})

    # ── Phase 4: Top-K Scoring ────────────────────────────────
    tw = w_eff + w_safe + w_cost
    we, ws, wc = w_eff/tw, w_safe/tw, w_cost/tw

    t0 = time.time()
    pool = sorted(results, key=lambda r: r["effectiveness"], reverse=True)[:top_k]
    for r in pool:
        r["score"] = round(we*r["effectiveness"] + ws*r["safety"] + wc*(10-r["cost"]), 4)
    ranked = sorted(pool, key=lambda r: r["score"], reverse=True)
    t_topk = time.time() - t0

    # ══════════════════════════════════════════════════════════
    # OUTPUT 1: কোন record decrypt হলো vs encrypted থাকলো
    # ══════════════════════════════════════════════════════════
    print()
    print("=" * 62)
    print("  OUTPUT 1: DECRYPTED vs STILL ENCRYPTED RECORDS")
    print("=" * 62)
    print("\n  Query symptoms :", user_symptoms)
    print("\n  DECRYPTED ({} matched out of {}):".format(len(matched), N))
    for rid in matched:
        info = next(e for e in idx if e["rid"] == rid)
        print("    Record {:3d} | {:20s} | Treatment: {}".format(
            rid, info["disease"], info["treatment"]))

    print("\n  STILL ENCRYPTED -- data never touched ({} records):".format(len(not_matched)))
    show = not_matched[:6]
    for rid in show:
        info = next(e for e in idx if e["rid"] == rid)
        print("    Record {:3d} | [LOCKED] | Disease: {}".format(rid, info["disease"]))
    if len(not_matched) > 6:
        print("    ... and {} more records remain encrypted".format(len(not_matched)-6))

    # ══════════════════════════════════════════════════════════
    # OUTPUT 2: 3-Party Share Reconstruction
    # ══════════════════════════════════════════════════════════
    print()
    print("=" * 62)
    print("  OUTPUT 2: 3-PARTY SHARE RECONSTRUCTION")
    print("=" * 62)
    for rec in results[:2]:
        print("\n  Treatment : {} | Disease: {}".format(rec["treatment"], rec["disease"]))
        for attr in ATTRS:
            x1, x2, x3 = rec["_shares"][attr]
            val = rec[attr]
            print("    {}:".format(attr))
            print("      P1 share = {:5d}".format(x1))
            print("      P2 share = {:5d}".format(x2))
            print("      P3 share = {:5d}".format(x3))
            print("      ({} + {} + {}) mod {} = {}  <-- original value".format(
                x1, x2, x3, P_MOD, val))

    # ══════════════════════════════════════════════════════════
    # OUTPUT 3: Recommendation
    # ══════════════════════════════════════════════════════════
    print()
    print("=" * 62)
    print("  OUTPUT 3: TREATMENT RECOMMENDATION (Top-{})".format(top_k))
    print("=" * 62)
    print("\n  Score = {:.2f}*effectiveness + {:.2f}*safety + {:.2f}*(10-cost)".format(we, ws, wc))
    print()
    print("  +--------+----------------------+-----+------+------+--------+")
    print("  |  Rank  |  Treatment           | Eff | Safe | Cost | Score  |")
    print("  +--------+----------------------+-----+------+------+--------+")
    for i, r in enumerate(ranked, 1):
        print("  |  #{:1d}    |  {:20s}|  {:2d} |   {:2d} |   {:2d} | {:.4f}|".format(
            i, r["treatment"], r["effectiveness"], r["safety"], r["cost"], r["score"]))
    print("  +--------+----------------------+-----+------+------+--------+")

    # ══════════════════════════════════════════════════════════
    # OUTPUT 4: Performance Metrics
    # ══════════════════════════════════════════════════════════
    enc_calls = N * 3 * 3
    dec_calls = len(matched) * 3 * 3
    print()
    print("=" * 62)
    print("  OUTPUT 4: PERFORMANCE METRICS")
    print("=" * 62)
    print()
    print("  Metric                         Value")
    print("  " + "-" * 48)
    print("  Encryption time (total)    {:>10.4f} ms  [{} encrypt calls]".format(
        t_enc*1000, enc_calls))
    print("  Encryption time (per share){:>10.6f} ms".format(
        t_enc*1000/enc_calls if enc_calls else 0))
    print("  Decryption time (total)    {:>10.4f} ms  [{} decrypt calls]".format(
        t_dec*1000, dec_calls))
    print("  Decryption time (per share){:>10.6f} ms".format(
        t_dec*1000/dec_calls if dec_calls else 0))
    print("  Share generation time      {:>10.4f} ms  [{} records]".format(
        t_share*1000, N))
    print("  Top-K execution time       {:>10.4f} ms".format(t_topk*1000))
    print("  Memory / storage overhead  {:>10.2f} KB  [ciphertexts only]".format(
        mem_bytes/1024))
    print("  Selective decryption eff.  {:>5d} / {:3d} records decrypted  ({:.1f}% of dataset)".format(
        len(matched), N, 100*len(matched)/N))
    print()


# ═══════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════
print("\n>>> DEMO 1: fever + headache")
run(["fever", "headache"],     top_k=3, w_eff=0.50, w_safe=0.35, w_cost=0.15, seed=42)

print("\n>>> DEMO 2: diabetes + frequent_urination")
run(["diabetes","frequent_urination"], top_k=3, w_eff=0.40, w_safe=0.45, w_cost=0.15, seed=99)

print("\n>>> DEMO 3: joint_pain + swelling")
run(["joint_pain","swelling"], top_k=3, w_eff=0.35, w_safe=0.50, w_cost=0.15, seed=7)
