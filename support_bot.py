
import re
import csv
import math
import random
import string
import collections
import os
import sys

# 0.  LOAD DATASET FROM CSV

def load_dataset(csv_path: str) -> list:
    """
    Load dataset from a CSV file.h
    Expected columns: question, intent, sentiment
    Returns a list of (question, intent, sentiment) tuples.
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] Dataset file not found: {csv_path}")
        print("  Please place 'dataset.csv' in the same folder as this script.")
        print("  Required columns: question, intent, sentiment")
        sys.exit(1)

    data = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            q   = row.get("question", "").strip()
            i   = row.get("intent",   "").strip().lower()
            s   = row.get("sentiment","neutral").strip().lower()
            if q and i:
                data.append((q, i, s))

    if not data:
        print(f"[ERROR] No valid rows found in {csv_path}")
        sys.exit(1)

    print(f"  Loaded {len(data)} rows from '{csv_path}'")
    return data


# ─── Canned responses per intent
RESPONSES = {

    "forest_type": (
        "Forests include mangrove, tropical, coniferous, temperate, and alpine ecosystems. "
        "Forests provide oxygen, biodiversity, and environmental protection."
    ),

    "wildlife": (
        "Forests support wildlife including birds, mammals, insects, reptiles, "
        "and endangered species."
    ),

    "conservation": (
        "Forest conservation focuses on protecting forests, reducing illegal logging, "
        "and restoring damaged ecosystems."
    ),

    "planting": (
        "Tree plantation helps reduce pollution and improves biodiversity. "
        "Choose native species and water regularly."
    ),

    "fire_risk": (
        "Forest fires can spread quickly. Avoid open flames and report smoke immediately."
    ),

    "tourism": (
        "Forests offer eco-tourism opportunities including hiking, camping, "
        "and wildlife observation."
    ),

    "contact": (
        "For forest emergencies or information contact your local forest department."
    ),

    "climate": (
        "Forests absorb carbon dioxide and help regulate temperature and rainfall."
    ),

    "deforestation": (
        "Deforestation causes habitat destruction, climate change, and soil erosion."
    ),

    "greeting": (
        "Hello! Welcome to Forest Information Assistant. "
        "Ask me about forests, wildlife, climate, planting, and conservation."
    ),

    "unknown": (
        "Sorry, I could not understand. Ask about forests, wildlife, climate, or tourism."
    ),
}

# 1.  CONTRACTION EXPANSION

CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "i'm": "i am",
    "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will",
    "you'd": "you would", "it's": "it is", "we're": "we are",
    "they're": "they are", "that's": "that is", "there's": "there is",
    "what's": "what is", "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not", "haven't": "have not",
    "hasn't": "has not", "wouldn't": "would not", "couldn't": "could not",
    "shouldn't": "should not", "let's": "let us",
}

def expand_contractions(text: str) -> str:
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(k) for k in CONTRACTIONS) + r')\b',
        re.IGNORECASE
    )
    def replace(m):
        word = m.group(0)
        expanded = CONTRACTIONS[word.lower()]
        return expanded[0].upper() + expanded[1:] if word[0].isupper() else expanded
    return pattern.sub(replace, text)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TOKENIZATION
# ─────────────────────────────────────────────────────────────────────────────

def word_tokenize(text: str) -> list:
    """Lowercase, expand contractions, strip punctuation, split on whitespace."""
    text = expand_contractions(text.lower())
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [t for t in text.split() if t]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  STOP WORD REMOVAL
# ─────────────────────────────────────────────────────────────────────────────

STOP_WORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall",
    "can","i","you","he","she","it","we","they","me","him","her","us","them",
    "my","your","his","its","our","their","this","that","these","those",
    "what","which","who","when","where","why","how","all","some","not","just",
    "also","very","so","more","most","other","any","each","about","get","s",
}

def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS]


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PORTER STEMMER
# ─────────────────────────────────────────────────────────────────────────────

class PorterStemmer:
    VOWELS = set("aeiou")

    def _is_vowel(self, word, i):
        c = word[i]
        if c in self.VOWELS:
            return True
        if c == 'y' and i > 0:
            return word[i - 1] not in self.VOWELS
        return False

    def _measure(self, stem):
        n, i, count = len(stem), 0, 0
        while i < n and not self._is_vowel(stem, i):
            i += 1
        while i < n:
            while i < n and self._is_vowel(stem, i):
                i += 1
            while i < n and not self._is_vowel(stem, i):
                i += 1
            if i < n or (i == n and any(self._is_vowel(stem, j) for j in range(len(stem)))):
                count += 1
                break
            count += 1
        return count

    def _has_vowel(self, stem):
        return any(self._is_vowel(stem, i) for i in range(len(stem)))

    def _ends_double_consonant(self, word):
        return (len(word) >= 2 and word[-1] == word[-2]
                and word[-1] not in self.VOWELS)

    def _cvc(self, word):
        n = len(word)
        if n < 3:
            return False
        return (not self._is_vowel(word, n - 1) and
                self._is_vowel(word, n - 2) and
                not self._is_vowel(word, n - 3) and
                word[-1] not in 'wxy')

    def stem(self, word):
        if len(word) <= 2:
            return word
        word = word.lower()

        if word.endswith("sses"):   word = word[:-2]
        elif word.endswith("ies"):  word = word[:-2]
        elif word.endswith("ss"):   pass
        elif word.endswith("s"):    word = word[:-1]

        if word.endswith("eed"):
            if self._measure(word[:-3]) > 0:
                word = word[:-1]
        elif word.endswith("ed"):
            stem = word[:-2]
            if self._has_vowel(stem):
                word = stem
                if word.endswith(("at","bl","iz")):
                    word += "e"
                elif self._ends_double_consonant(word) and not word.endswith(('l','s','z')):
                    word = word[:-1]
                elif self._measure(word) == 1 and self._cvc(word):
                    word += "e"
        elif word.endswith("ing"):
            stem = word[:-3]
            if self._has_vowel(stem):
                word = stem
                if word.endswith(("at","bl","iz")):
                    word += "e"
                elif self._ends_double_consonant(word) and not word.endswith(('l','s','z')):
                    word = word[:-1]
                elif self._measure(word) == 1 and self._cvc(word):
                    word += "e"

        if word.endswith("y") and self._has_vowel(word[:-1]):
            word = word[:-1] + "i"

        step2 = {
            "ational":"ate","tional":"tion","enci":"ence","anci":"ance",
            "izer":"ize","alli":"al","entli":"ent","ousli":"ous",
            "ization":"ize","ation":"ate","alism":"al","iveness":"ive",
            "fulness":"ful","ousness":"ous","aliti":"al","iviti":"ive",
            "biliti":"ble",
        }
        for sfx, rep in step2.items():
            if word.endswith(sfx) and self._measure(word[:-len(sfx)]) > 0:
                word = word[:-len(sfx)] + rep
                break

        step3 = {"icate":"ic","ative":"","alize":"al","iciti":"ic","ical":"ic","ful":"","ness":""}
        for sfx, rep in step3.items():
            if word.endswith(sfx) and self._measure(word[:-len(sfx)]) > 0:
                word = word[:-len(sfx)] + rep
                break

        step4 = ["al","ance","ence","er","ic","able","ible","ant","ement",
                 "ment","ent","ou","ism","ate","iti","ous","ive","ize"]
        for sfx in step4:
            if word.endswith(sfx) and self._measure(word[:-len(sfx)]) > 1:
                word = word[:-len(sfx)]
                break
        if word.endswith("ion"):
            stem = word[:-3]
            if self._measure(stem) > 1 and stem and stem[-1] in 'st':
                word = stem

        if word.endswith("e"):
            stem = word[:-1]
            if self._measure(stem) > 1:
                word = stem
            elif self._measure(stem) == 1 and not self._cvc(stem):
                word = stem

        if self._measure(word) > 1 and self._ends_double_consonant(word) and word.endswith("l"):
            word = word[:-1]

        return word

STEMMER = PorterStemmer()

def stem_tokens(tokens: list) -> list:
    return [STEMMER.stem(t) for t in tokens]

def preprocess(text: str, stem=True, remove_sw=True) -> list:
    tokens = word_tokenize(text)
    if remove_sw:
        tokens = remove_stopwords(tokens)
    if stem:
        tokens = stem_tokens(tokens)
    return tokens


# 5.  TF-IDF + COSINE SIMILARITY

class TFIDF:
    def __init__(self):
        self.idf        = {}
        self.doc_vectors = []
        self.corpus_tokens = []

    def fit(self, documents: list):
        self.corpus_tokens = [preprocess(d) for d in documents]
        N  = len(self.corpus_tokens)
        df = collections.defaultdict(int)
        for tokens in self.corpus_tokens:
            for t in set(tokens):
                df[t] += 1
        for term, freq in df.items():
            self.idf[term] = math.log((1 + N) / (1 + freq)) + 1.0
        self.doc_vectors = []
        for tokens in self.corpus_tokens:
            tf  = collections.Counter(tokens)
            vec = {t: (cnt / len(tokens)) * self.idf[t]
                   for t, cnt in tf.items() if t in self.idf}
            self.doc_vectors.append(vec)

    def transform(self, text: str) -> dict:
        tokens = preprocess(text)
        tf = collections.Counter(tokens)
        N  = len(self.doc_vectors)
        vec = {}
        for t, cnt in tf.items():
            idf_val = self.idf.get(t, math.log((N + 2) / 1) + 1.0)
            vec[t]  = (cnt / max(len(tokens), 1)) * idf_val
        return vec


def cosine_similarity(va: dict, vb: dict) -> float:
    if not va or not vb:
        return 0.0
    common = set(va) & set(vb)
    dot    = sum(va[t] * vb[t] for t in common)
    mag_a  = math.sqrt(sum(v * v for v in va.values()))
    mag_b  = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


# 6.  NAIVE BAYES CLASSIFIER

class NaiveBayesClassifier:
    def __init__(self):
        self.classes        = []
        self.log_prior      = {}
        self.log_likelihood = {}
        self.vocab          = set()

    def train(self, documents: list, labels: list):
        self.classes  = list(set(labels))
        N             = len(documents)
        class_docs    = collections.defaultdict(list)
        for doc, label in zip(documents, labels):
            class_docs[label].append(preprocess(doc))
        self.vocab = set(t for docs in class_docs.values() for tokens in docs for t in tokens)
        V = len(self.vocab)
        for cls in self.classes:
            docs       = class_docs[cls]
            self.log_prior[cls] = math.log(len(docs) / N)
            all_tokens = [t for doc in docs for t in doc]
            total      = len(all_tokens) + V
            term_count = collections.Counter(all_tokens)
            self.log_likelihood[cls] = {
                t: math.log((term_count.get(t, 0) + 1) / total)
                for t in self.vocab
            }

    def predict(self, text: str) -> tuple:
        tokens = preprocess(text)
        scores = {}
        for cls in self.classes:
            score = self.log_prior[cls]
            for t in tokens:
                score += self.log_likelihood[cls].get(t, 0.0)
            scores[cls] = score
        best = max(scores, key=scores.__getitem__)
        return best, scores

    def predict_proba(self, text: str) -> dict:
        _, scores = self.predict(text)
        max_s = max(scores.values())
        exp_s = {c: math.exp(s - max_s) for c, s in scores.items()}
        total = sum(exp_s.values())
        return {c: v / total for c, v in exp_s.items()}



# 7.  EDIT DISTANCE — SPELL CHECKER

def levenshtein(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp   = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost      = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j]  = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[m][n]

class SpellChecker:
    def __init__(self, vocab: set):
        self.vocab = sorted(vocab)

    def correct(self, word: str, max_dist: int = 2) -> str:
        best, best_d = word, max_dist + 1
        for v in self.vocab:
            d = levenshtein(word, v)
            if d < best_d:
                best, best_d = v, d
        return best if best_d <= max_dist else word

    def correct_sentence(self, text: str) -> str:

        tokens = word_tokenize(text)

        KEEP = {
            "how",
            "where",
            "when",
            "what",
            "which",
            "who",
            "many",
            "pakistan",
            "forest",
            "forests"
        }
        corrected = []
        for t in tokens:
            if (
                    len(t) <= 3
                    or t in KEEP
                    or t.isdigit()
            ):
                corrected.append(t)
            else:
                corrected.append(self.correct(t))
        return " ".join(corrected)

# 8.  SENTIMENT ANALYSIS (Lexicon-Based)

POSITIVE_WORDS = {
    "good","great","excellent","amazing","wonderful","fantastic","awesome",
    "happy","pleased","satisfied","love","like","perfect","best","helpful",
    "fast","efficient","friendly","kind","recommend","glad","thank","thanks",
    "appreciate","nice","outstanding","superb","enjoy","convenient","smooth",
    "easy","quick","prompt","reliable","impressed","delight","splendid",
}
NEGATIVE_WORDS = {
    "bad","terrible","horrible","awful","poor","worst","hate","dislike",
    "unhappy","disappointed","frustrated","angry","furious","upset","wrong",
    "broken","damaged","delayed","late","missing","incorrect","overcharged",
    "rude","useless","slow","unacceptable","complaint","problem","issue",
    "error","mistake","failed","never","cheated","scam","fraud","waste",
    "pathetic","unresolved","miserable",
}
INTENSIFIERS = {"very","extremely","really","absolutely","totally","quite"}
NEGATIONS    = {"not","no","never","neither","nor","without","hardly"}

def analyse_sentiment(text: str) -> dict:
    tokens  = word_tokenize(text)
    pos, neg = 0, 0
    negate   = False
    intensity = 1.0
    for token in tokens:
        if token in NEGATIONS:
            negate = True; continue
        if token in INTENSIFIERS:
            intensity = 1.5; continue
        if token in POSITIVE_WORDS:
            neg += intensity if negate else 0
            pos += 0 if negate else intensity
        elif token in NEGATIVE_WORDS:
            pos += intensity if negate else 0
            neg += 0 if negate else intensity
        negate = False; intensity = 1.0
    score = (pos - neg) / max(pos + neg, 1)
    label = "positive" if score > 0.1 else ("negative" if score < -0.1 else "neutral")
    return {"label": label, "score": round(score, 3), "pos": int(pos), "neg": int(neg)}


# 9.  EVALUATION METRICS

def macro_avg(y_true: list, y_pred: list, classes: list) -> dict:
    tp = collections.defaultdict(int)
    fp = collections.defaultdict(int)
    fn = collections.defaultdict(int)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    per_class = {}
    for cls in classes:
        prec = tp[cls] / max(tp[cls] + fp[cls], 1)
        rec  = tp[cls] / max(tp[cls] + fn[cls], 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)
        per_class[cls] = {"precision": round(prec, 3),
                          "recall":    round(rec,  3),
                          "f1":        round(f1,   3)}
    accuracy       = sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
    macro_p        = sum(v["precision"] for v in per_class.values()) / len(classes)
    macro_r        = sum(v["recall"]    for v in per_class.values()) / len(classes)
    macro_f        = sum(v["f1"]        for v in per_class.values()) / len(classes)
    return {
        "accuracy":        round(accuracy, 3),
        "macro_precision": round(macro_p,  3),
        "macro_recall":    round(macro_r,  3),
        "macro_f1":        round(macro_f,  3),
        "per_class":       per_class,
    }


# 10.  SUPPORT BOT

class SupportBot:
    def __init__(self, csv_path: str = "dataset.csv"):
        print("Initialising SupportBot …")
        raw_data = load_dataset(csv_path)

        self.questions = [row[0] for row in raw_data]
        self.intents   = [row[1] for row in raw_data]

        print("  [1/3] Building TF-IDF index …")
        self.tfidf = TFIDF()
        self.tfidf.fit(self.questions)

        print("  [2/3] Training Naive Bayes classifier …")
        self.nb = NaiveBayesClassifier()
        self.nb.train(self.questions, self.intents)

        print("  [3/3] Building spell checker …")
        vocab = set()
        for q in self.questions:
            vocab.update(word_tokenize(q))
        for r in RESPONSES.values():
            vocab.update(word_tokenize(r))
        self.spell = SpellChecker(vocab)

        print("  Ready.\n")
        self.history = []

    # ── Intent detection
    def _intent_cosine(self, query: str) -> tuple:
        q_vec = self.tfidf.transform(query)
        best_score, best_intent = 0.0, "unknown"
        for idx, d_vec in enumerate(self.tfidf.doc_vectors):
            sim = cosine_similarity(q_vec, d_vec)
            if sim > best_score:
                best_score, best_intent = sim, self.intents[idx]
        return best_intent, best_score

    def _intent_nb(self, query: str) -> tuple:
        intent, _ = self.nb.predict(query)
        proba      = self.nb.predict_proba(query)
        return intent, proba.get(intent, 0.0)

    def _intent_rules(self, query: str) -> str:
        q     = query.lower()
        rules = {

            "forest_type": [
                "forest",
                "forests",
                "jungle",
                "tree",
                "trees",
                "where are forests",
                "how many forests",
                "types of forest",
                "forest in pakistan",
                "location"
            ],

            "wildlife": [
                "animal",
                "bird",
                "wildlife",
                "species",
                "habitat"
            ],

            "conservation": [
                "protect",
                "save",
                "conservation",
                "environment",
                "preserve"
            ],

            "planting": [
                "plant",
                "tree plantation",
                "grow",
                "seed"
            ],

            "fire_risk": [
                "fire",
                "smoke",
                "wildfire",
                "burn"
            ],

            "tourism": [
                "visit",
                "tour",
                "travel",
                "camp",
                "hiking"
            ],

            "contact": [
                "contact",
                "department",
                "help",
                "report"
            ],

            "climate": [
                "climate",
                "temperature",
                "weather",
                "rain"
            ],

            "deforestation": [
                "cutting",
                "logging",
                "deforestation",
                "destroy"
            ],

            "greeting": [
                "hello",
                "hi",
                "salam",
                "hey"
            ]

        }
        scores = {intent: sum(1 for kw in kws if kw in q)
                  for intent, kws in rules.items()}
        best = max(scores, key=scores.__getitem__)
        return best if scores[best] > 0 else "unknown"

    def _detect_intent(self, query: str) -> dict:
        nb_intent,  nb_conf  = self._intent_nb(query)
        cos_intent, cos_sim  = self._intent_cosine(query)
        rule_intent           = self._intent_rules(query)

        votes = collections.Counter()
        votes[nb_intent]   += 2 * nb_conf
        votes[cos_intent]  += 2 * cos_sim
        votes[rule_intent] += 1.0

        final_intent = max(votes, key=votes.__getitem__)
        confidence   = votes[final_intent] / sum(votes.values()) if votes else 0.0
        return {
            "intent":     final_intent,
            "confidence": round(confidence, 3),
            "nb":         {"intent": nb_intent,  "conf": round(nb_conf,  3)},
            "cosine":     {"intent": cos_intent, "sim":  round(cos_sim,  3)},
            "rule":       {"intent": rule_intent},
        }

    # ── Main respond
    def respond(self, user_input: str, verbose: bool = True) -> str:
        raw = user_input.strip()
        if not raw:
            return "Please type a message."

        corrected    = self.spell.correct_sentence(raw)
        spell_changed = corrected.lower() != raw.lower()

        sentiment   = analyse_sentiment(raw)
        intent_info = self._detect_intent(corrected)
        intent      = intent_info["intent"]

        tokens  = preprocess(raw, stem=False, remove_sw=False)
        no_sw   = remove_stopwords(tokens)
        stemmed = stem_tokens(no_sw)

        response = RESPONSES.get(intent, RESPONSES["unknown"])
        if sentiment["label"] == "negative" and intent != "complaint":
            response = "We're sorry to hear you're having trouble. " + response

        turn = {
            "user":         raw,
            "corrected":    corrected if spell_changed else None,
            "sentiment":    sentiment,
            "intent":       intent_info,
            "tokens":       tokens,
            "no_stopwords": no_sw,
            "stemmed":      stemmed,
            "response":     response,
        }
        self.history.append(turn)

        if verbose:
            self._print_turn(turn)
        return response

    # ── Pretty-print
    def _print_turn(self, turn: dict):
        SEP = "─" * 70
        print(f"\n{SEP}")
        print(f"  USER : {turn['user']}")
        if turn["corrected"]:
            print(f"  SPELL-CORRECTED : {turn['corrected']}")
        print(f"{SEP}")
        print(f"  TOKENS       : {turn['tokens'][:12]}")
        print(f"  NO STOPWORDS : {turn['no_stopwords'][:10]}")
        print(f"  STEMMED      : {turn['stemmed'][:10]}")
        s = turn["sentiment"]
        print(f"  SENTIMENT    : {s['label'].upper()}  "
              f"(score={s['score']}, pos={s['pos']}, neg={s['neg']})")
        info = turn["intent"]
        print(f"  INTENT       : {info['intent'].upper()}  "
              f"(confidence={info['confidence']})")
        print(f"    ├─ NB      : {info['nb']['intent']}  (conf={info['nb']['conf']})")
        print(f"    ├─ Cosine  : {info['cosine']['intent']}  (sim={info['cosine']['sim']})")
        print(f"    └─ Rules   : {info['rule']['intent']}")
        print(f"{SEP}")
        print(f"  BOT  : {turn['response']}")
        print(f"{SEP}")


# 11.  EVALUATION

def run_evaluation(bot: SupportBot, raw_data: list):
    """80/20 train-test split. Compares full pipeline vs zero-shot (rules only)."""
    print("\n" + "═" * 70)
    print("  EVALUATION  (80/20 train-test split)")
    print("═" * 70)

    data = list(raw_data)
    random.seed(42)
    random.shuffle(data)
    split    = int(0.8 * len(data))
    test     = data[split:]

    y_true, y_pred       = [], []
    y_true_zs, y_pred_zs = [], []

    for question, true_intent, _ in test:
        info = bot._detect_intent(question)
        y_pred.append(info["intent"])
        y_true.append(true_intent)

        zs = bot._intent_rules(question)
        y_pred_zs.append(zs if zs != "unknown" else "greeting")
        y_true_zs.append(true_intent)

    classes = sorted(set(y_true))
    results  = macro_avg(y_true,    y_pred,    classes)
    zs_res   = macro_avg(y_true_zs, y_pred_zs, classes)

    print("\n  [Full Pipeline: NB + TF-IDF Cosine + Rules]")
    print(f"  Accuracy       : {results['accuracy']}")
    print(f"  Macro Precision: {results['macro_precision']}")
    print(f"  Macro Recall   : {results['macro_recall']}")
    print(f"  Macro F1       : {results['macro_f1']}")
    print()
    print(f"  {'Intent':<12} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("  " + "-" * 42)
    for cls, m in results["per_class"].items():
        print(f"  {cls:<12} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>8.3f}")

    print("\n  [Zero-Shot Baseline: Rules Only]")
    print(f"  Accuracy : {zs_res['accuracy']}")
    print(f"  Macro F1 : {zs_res['macro_f1']}")

    delta_acc = round(results['accuracy'] - zs_res['accuracy'], 3)
    delta_f1  = round(results['macro_f1'] - zs_res['macro_f1'],  3)
    print(f"\n  Improvement over zero-shot → ΔAcc={delta_acc:+.3f}  ΔF1={delta_f1:+.3f}")
    print("═" * 70)


# 12.  MAIN

DEMO_QUERIES = [

"Hello",

"What forests exist?",

"Which animals live in forests?",

"How can forests be protected?",

"How do I plant trees?",

"Forest fire warning",

"Can tourists visit forests?",

"How do forests affect climate?",

"What is deforestation?",

"Pakistan mein jungle kahan hain?"
]
def print_header():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║      DOMAIN-SPECIFIC SUPPORT BOT — Forest Information Assistant      ║
║      Pure Python NLP  |  No Third-Party Libraries                    ║
║                                                                      ║
║  NLP: Tokenization · Stopwords · Stemming · TF-IDF · Cosine Sim      ║
║       Naive Bayes · Edit Distance (Spell) · Sentiment Analysis       ║
║  Evaluation: Precision / Recall / F1 / Accuracy                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

def main():
    # ── Dataset path ──────────────────────────────────────────────────────────
    csv_path = "dataset.csv"
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]

    print_header()
    bot      = SupportBot(csv_path=csv_path)
    raw_data = load_dataset(csv_path)   # already validated inside SupportBot

    # ── Demo ──────────────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  DEMO  —  sample queries")
    print("═" * 70)
    for q in DEMO_QUERIES:
        bot.respond(q, verbose=True)

    # ── Evaluation ────────────────────────────────────────────────────────────
    run_evaluation(bot, raw_data)

    # ── Corpus stats ──────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  CORPUS STATISTICS")
    print("═" * 70)
    all_tokens = [t for q in bot.questions for t in word_tokenize(q)]
    freq       = collections.Counter(all_tokens)
    print(f"  Total questions  : {len(bot.questions)}")
    print(f"  Vocabulary size  : {len(set(all_tokens))}")
    print(f"  Total tokens     : {len(all_tokens)}")
    print(f"  Top-10 unigrams  : {freq.most_common(10)}")
    intent_cnt = collections.Counter(bot.intents)
    print(f"  Intent distribution:")
    for intent, cnt in sorted(intent_cnt.items()):
        print(f"    {intent:<12} : {cnt}")
    print("═" * 70)

    # ── Interactive mode ──────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  INTERACTIVE MODE  (type 'quit' to exit)")
    print("═" * 70)
    while True:
        try:
            user_input = input("\n  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  [Session ended]")
            break
        if user_input.lower() in {"quit", "exit", "bye", "q"}:
            print("  Bot: Thank you for reaching out. Have a great day!")
            break
        if not user_input:
            continue
        bot.respond(user_input, verbose=True)


if __name__ == "__main__":
    main()
