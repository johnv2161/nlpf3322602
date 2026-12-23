# ==================================================================================================
# 1. Libraries & Setup
# ==================================================================================================
pip install torch matplotlib nltk scikit-learn gensim numpy pandas datasets --quiet

import re
import time
import copy
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
import gensim.downloader as api
from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize
from sklearn.metrics import f1_score, precision_recall_fscore_support, average_precision_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

# ==================================================================================================
# 2. Dataset Loading & Splitting
# ==================================================================================================
dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
three_train = dataset["train"]
three_test = dataset["test"]
target_names = ["negative", "neutral", "positive"]

X_train, X_val, y_train, y_val = train_test_split(
    three_train["text"],
    three_train["label"],
    test_size=0.3,
    random_state=SEED,
    stratify=three_train["label"]
)

X_test, y_test = three_test["text"][:3000], three_test["label"][:3000]
y_train = np.array(y_train)
y_val = np.array(y_val)
y_test = np.array(y_test)

# ==================================================================================================
# 3. Preprocessing (NLTK) & Dataset Statistics
# ==================================================================================================
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

def tokenize_samples(samples):
    tokenized_samples = []
    sl = re.compile(r"\n|\t|--|\*")
    for sample in samples:
        tokens = []
        for sent in sent_tokenize(sample):
            for word in word_tokenize(sent):
                if word.lower() in STOP_WORDS or sl.search(word):
                    continue
                if word.strip():
                    tokens.append(word.replace('"', "'").strip().lower())
        tokenized_samples.append(tokens)
    return tokenized_samples

X_train_tokenized = tokenize_samples(X_train)
X_val_tokenized   = tokenize_samples(X_val)
X_test_tokenized  = tokenize_samples(X_test)

print("\n===============================================")
print("DATASET STATISTICS")
print("===============================================")
for split_name, X_split, y_split in [
    ("Train", X_train_tokenized, y_train),
    ("Dev",   X_val_tokenized,   y_val),
    ("Test",  X_test_tokenized,  y_test)
]:
    counts = np.bincount(y_split)
    dist_str = ", ".join([f"{target_names[i]}: {counts[i]}" for i in range(len(target_names))])
    avg_len = np.mean([len(doc) for doc in X_split])
    print(f"{split_name} ({len(X_split)} docs) | Avg length: {avg_len:.2f} tokens | {dist_str}")

vocab_set = set(word for doc in X_train_tokenized for word in doc)
print(f"Vocabulary size (unique tokens in Train): {len(vocab_set)}\n")

# ==================================================================================================
# 4. Feature Extraction: TF-IDF+SVD, Word2Vec Centroids, Padded Sequences
# ==================================================================================================
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform([" ".join(x) for x in X_train_tokenized])
X_val_tfidf   = vectorizer.transform([" ".join(x) for x in X_val_tokenized])
X_test_tfidf  = vectorizer.transform([" ".join(x) for x in X_test_tokenized])

best_svd_dim, best_c, best_lr_f1 = 500, 1.0, -1
for dim in [100, 300, 500]:
    svd_tmp = TruncatedSVD(n_components=dim, random_state=SEED)
    X_tr_tmp = svd_tmp.fit_transform(X_train_tfidf)
    X_v_tmp  = svd_tmp.transform(X_val_tfidf)
    for c in [0.1, 1, 2, 5]:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=SEED).fit(X_tr_tmp, y_train)
        f1 = f1_score(y_val, clf.predict(X_v_tmp), average="macro")
        if f1 > best_lr_f1:
            best_lr_f1, best_svd_dim, best_c = f1, dim, c

print(f"Best SVD dim: {best_svd_dim}, Best C: {best_c} -> Dev Macro-F1: {best_lr_f1:.4f}")

svd = TruncatedSVD(n_components=best_svd_dim, random_state=SEED)
X_train_svd = svd.fit_transform(X_train_tfidf)
X_val_svd   = svd.transform(X_val_tfidf)
X_test_svd  = svd.transform(X_test_tfidf)

print("Loading pre-trained Word2Vec embeddings...")
w2v = api.load("word2vec-google-news-300")
EMBED_DIM = 300

def compute_centroids(tokenized_docs, w2v_model, dim=EMBED_DIM):
    centroids = np.zeros((len(tokenized_docs), dim), dtype=np.float32)
    for i, doc in enumerate(tokenized_docs):
        vecs = [w2v_model[w] for w in doc if w in w2v_model]
        if vecs:
            centroids[i] = np.mean(vecs, axis=0)
    return centroids

X_train_w2v = compute_centroids(X_train_tokenized, w2v)
X_val_w2v   = compute_centroids(X_val_tokenized, w2v)
X_test_w2v  = compute_centroids(X_test_tokenized, w2v)

word2idx = {"<PAD>": 0, "<UNK>": 1}
for doc in X_train_tokenized:
    for token in doc:
        if token not in word2idx:
            word2idx[token] = len(word2idx)

embedding_matrix = np.zeros((len(word2idx), EMBED_DIM), dtype=np.float32)
rng = np.random.default_rng(SEED)
embedding_matrix[1] = rng.normal(scale=0.1, size=(EMBED_DIM,))
for word, idx in word2idx.items():
    if word in w2v:
        embedding_matrix[idx] = w2v[word]
    elif idx > 1:
        embedding_matrix[idx] = embedding_matrix[1]

embedding_tensor = torch.tensor(embedding_matrix, dtype=torch.float32)

MAX_LEN = 40
def encode_and_pad(tokenized_docs, word2idx, max_len=MAX_LEN):
    encoded = np.zeros((len(tokenized_docs), max_len), dtype=np.int64)
    for i, doc in enumerate(tokenized_docs):
        ids = [word2idx.get(tok, 1) for tok in doc[:max_len]]
        encoded[i, :len(ids)] = ids
    return torch.tensor(encoded, dtype=torch.long)

X_train_seq = encode_and_pad(X_train_tokenized, word2idx)
X_val_seq   = encode_and_pad(X_val_tokenized, word2idx)
X_test_seq  = encode_and_pad(X_test_tokenized, word2idx)

seq_train_loader = DataLoader(
    TensorDataset(X_train_seq, torch.tensor(y_train, dtype=torch.long)),
    batch_size=256, shuffle=True
)
seq_val_loader = DataLoader(
    TensorDataset(X_val_seq, torch.tensor(y_val, dtype=torch.long)),
    batch_size=256, shuffle=False
)

# ==================================================================================================
# 5. Baseline 1 (Majority) & Baseline 2 (Logistic Regression)
# ==================================================================================================
majority_clf = DummyClassifier(strategy="most_frequent").fit(X_train_svd, y_train)

print("\n--- Tuning Logistic Regression (Baseline 2) ---")
best_c, best_lr_f1 = 0.01, -1
for c in [0.01, 0.1, 1, 2, 5, 10]:
    clf = LogisticRegression(C=c, max_iter=1000, random_state=SEED).fit(X_train_svd, y_train)
    f1 = f1_score(y_val, clf.predict(X_val_svd), average="macro")
    print(f"  C = {c:<5} -> Dev Macro-F1 = {f1:.4f}")
    if f1 > best_lr_f1:
        best_lr_f1, best_c = f1, c

lr_svd = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED).fit(X_train_svd, y_train)

# ==================================================================================================
# 6. Baseline 3: MLP Classifier
# ==================================================================================================
class MLPClassifier(nn.Module):
    def __init__(self, input_dim=300, hidden_dims=(256, 128), dropout=0.3, num_classes=3):
        super().__init__()
        layers, in_d = [], input_dim
        for h_d in hidden_dims:
            layers.extend([nn.Linear(in_d, h_d), nn.ReLU(), nn.Dropout(dropout)])
            in_d = h_d
        layers.append(nn.Linear(in_d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, X_np):
        self.eval()
        X_t = torch.tensor(X_np, dtype=torch.float32)
        probs = []
        for i in range(0, len(X_t), 512):
            logits = self(X_t[i:i+512].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, X_np):
        return np.argmax(self.predict_proba(X_np), axis=1)

mlp_train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_w2v), torch.tensor(y_train, dtype=torch.long)),
    batch_size=256, shuffle=True
)
mlp_val_loader = DataLoader(
    TensorDataset(torch.tensor(X_val_w2v), torch.tensor(y_val, dtype=torch.long)),
    batch_size=256, shuffle=False
)

def train_torch_model(model, train_loader, val_loader, epochs=15, lr=1e-3, clip_norm=None):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss, best_weights, best_epoch = float("inf"), None, 0
    train_losses, val_losses = [], []

    _sync()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            tr_loss += loss.item() * len(by)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item() * len(by)
        val_loss /= len(val_loader.dataset)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    _sync()
    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_weights)
    return model, train_losses, val_losses, best_val_loss, best_epoch, train_time_s

print("\n--- Tuning MLP Classifier (Baseline 3) ---")
best_mlp_loss, best_mlp_model, best_mlp_cfg, best_mlp_time = float("inf"), None, None, 0.0
for h_dims, drop in [((256,), 0.3), ((256, 128), 0.3), ((256, 128), 0.5)]:
    m = MLPClassifier(EMBED_DIM, h_dims, drop, 3)
    m, _, _, v_loss, _, t_s = train_torch_model(m, mlp_train_loader, mlp_val_loader, epochs=25, lr=1e-3)
    f1 = f1_score(y_val, m.predict(X_val_w2v), average="macro")
    print(f"  hidden={h_dims}, dropout={drop} -> Dev Loss={v_loss:.4f}, Dev Macro-F1={f1:.4f}, Time={t_s:.2f}s")
    if v_loss < best_mlp_loss:
        best_mlp_loss, best_mlp_model, best_mlp_cfg, best_mlp_time = v_loss, m, (h_dims, drop), t_s

# ==================================================================================================
# 7. Model 4: BiRNN + Self-Attention  &  Model 5: TextCNN
# ==================================================================================================
class BiRNNAttentionClassifier(nn.Module):
    def __init__(
        self, embedding_weights, hidden_size=128, num_layers=2,
        dropout=0.3, attn_layers=2, rnn_type="GRU", num_classes=3
    ):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_weights, freeze=True, padding_idx=0)
        emb_dim = embedding_weights.shape[1]
        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = nn.GRU if rnn_type == "GRU" else nn.LSTM

        self.rnn = rnn_cls(
            input_size=emb_dim, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=rnn_dropout
        )
        rnn_out_dim = hidden_size * 2

        if attn_layers == 1:
            self.attention = nn.Linear(rnn_out_dim, 1)
        else:
            self.attention = nn.Sequential(
                nn.Linear(rnn_out_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1)
            )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_out_dim, num_classes)

    def forward(self, x):
        mask = (x != 0)
        emb = self.dropout(self.embedding(x))
        rnn_out, _ = self.rnn(emb)
        attn_scores = self.attention(rnn_out).squeeze(-1).masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        context = torch.sum(rnn_out * attn_weights, dim=1)
        return self.fc(self.dropout(context))

    @torch.no_grad()
    def predict_proba(self, X_tensor):
        self.eval()
        probs = []
        for i in range(0, len(X_tensor), 512):
            logits = self(X_tensor[i:i+512].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, X_tensor):
        return np.argmax(self.predict_proba(X_tensor), axis=1)


class TextCNNClassifier(nn.Module):
    def __init__(
        self, embedding_weights, num_filters=128,
        kernel_sizes=(2, 3, 4), dropout=0.4, num_classes=3
    ):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_weights, freeze=True, padding_idx=0)
        emb_dim = embedding_weights.shape[1]
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=emb_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.dropout(self.embedding(x)).transpose(1, 2)
        pooled = [torch.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))

    @torch.no_grad()
    def predict_proba(self, X_tensor):
        self.eval()
        probs = []
        for i in range(0, len(X_tensor), 512):
            logits = self(X_tensor[i:i+512].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, X_tensor):
        return np.argmax(self.predict_proba(X_tensor), axis=1)


EPOCHS = 15

print("\n--- Tuning BiRNN + Self-Attention ---")
rnn_configs = [
    {"hidden_size": 64,  "num_layers": 1, "dropout": 0.3, "attn_layers": 1, "rnn_type": "GRU"},
    {"hidden_size": 128, "num_layers": 2, "dropout": 0.3, "attn_layers": 1, "rnn_type": "GRU"},
    {"hidden_size": 128, "num_layers": 2, "dropout": 0.4, "attn_layers": 2, "rnn_type": "GRU"},
    {"hidden_size": 128, "num_layers": 2, "dropout": 0.4, "attn_layers": 2, "rnn_type": "LSTM"},
]
best_rnn_loss, best_rnn_model, best_rnn_hist, best_rnn_cfg, best_rnn_time = (
    float("inf"), None, None, None, 0.0
)
for cfg in rnn_configs:
    m = BiRNNAttentionClassifier(embedding_tensor, **cfg)
    m, tr_l, val_l, min_v_loss, b_ep, t_s = train_torch_model(
        m, seq_train_loader, seq_val_loader, epochs=EPOCHS, lr=1e-3, clip_norm=1.0
    )
    f1 = f1_score(y_val, m.predict(X_val_seq), average="macro")
    print(f"  {cfg} -> Best Ep={b_ep}, Dev Loss={min_v_loss:.4f}, Dev Macro-F1={f1:.4f}, Time={t_s:.2f}s ({t_s/EPOCHS:.2f}s/ep)")
    if min_v_loss < best_rnn_loss:
        best_rnn_loss, best_rnn_model, best_rnn_hist, best_rnn_cfg, best_rnn_time = (
            min_v_loss, m, (tr_l, val_l), cfg, t_s
        )
print(f"\nSelected Best BiRNN Config: {best_rnn_cfg} (Train Time: {best_rnn_time:.2f}s)")


print("\n--- Tuning TextCNN ---")
cnn_configs = [
    {"num_filters": 64,  "kernel_sizes": (2, 3, 4), "dropout": 0.3},
    {"num_filters": 128, "kernel_sizes": (2, 3, 4), "dropout": 0.4},
    {"num_filters": 128, "kernel_sizes": (3, 4, 5), "dropout": 0.5},
]
best_cnn_loss, best_cnn_model, best_cnn_hist, best_cnn_cfg, best_cnn_time = (
    float("inf"), None, None, None, 0.0
)
for cfg in cnn_configs:
    m = TextCNNClassifier(embedding_tensor, **cfg)
    m, tr_l, val_l, min_v_loss, b_ep, t_s = train_torch_model(
        m, seq_train_loader, seq_val_loader, epochs=EPOCHS, lr=1e-3, clip_norm=1.0
    )
    f1 = f1_score(y_val, m.predict(X_val_seq), average="macro")
    print(f"  {cfg} -> Best Ep={b_ep}, Dev Loss={min_v_loss:.4f}, Dev Macro-F1={f1:.4f}, Time={t_s:.2f}s ({t_s/EPOCHS:.2f}s/ep)")
    if min_v_loss < best_cnn_loss:
        best_cnn_loss, best_cnn_model, best_cnn_hist, best_cnn_cfg, best_cnn_time = (
            min_v_loss, m, (tr_l, val_l), cfg, t_s
        )
print(f"\nSelected Best TextCNN Config: {best_cnn_cfg} (Train Time: {best_cnn_time:.2f}s)")

# ==================================================================================================
# 8. Evaluation Tables & Time Benchmark
# ==================================================================================================
def build_evaluation_table(models_dict, y_true, split_name):
    rows = []
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    for model_name, (clf, X_split) in models_dict.items():
        y_pred = clf.predict(X_split)
        y_proba = clf.predict_proba(X_split)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
        )
        pr_auc = [average_precision_score(y_true_bin[:, i], y_proba[:, i]) for i in range(len(target_names))]
        row = {"Classifier": model_name}
        for i, cname in enumerate(target_names):
            row[f"Prec ({cname})"]   = round(prec[i], 4)
            row[f"Rec ({cname})"]    = round(rec[i], 4)
            row[f"F1 ({cname})"]     = round(f1[i], 4)
            row[f"PR-AUC ({cname})"] = round(pr_auc[i], 4)
        row["Macro Prec"]   = round(float(np.mean(prec)), 4)
        row["Macro Rec"]    = round(float(np.mean(rec)), 4)
        row["Macro F1"]     = round(float(np.mean(f1)), 4)
        row["Macro PR-AUC"] = round(float(np.mean(pr_auc)), 4)
        rows.append(row)
    df = pd.DataFrame(rows)
    print(f"\n{'='*120}\n {split_name.upper()} SET RESULTS\n{'='*120}")
    print(df.to_string(index=False))
    return df

def benchmark_inference(models_dict, n_runs=5, warmup=1):
    rows = []
    for model_name, (clf, X_split) in models_dict.items():
        n_samples = len(X_split)
        for _ in range(warmup):
            _ = clf.predict_proba(X_split)
        _sync()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = clf.predict_proba(X_split)
            _sync()
            times.append(time.perf_counter() - t0)
        mean_s, std_s = float(np.mean(times)), float(np.std(times))
        rows.append({
            "Classifier": model_name,
            "Samples": n_samples,
            "Mean Time (ms)": round(mean_s * 1000, 2),
            "Std (ms)": round(std_s * 1000, 2),
            "Latency (ms/sample)": round((mean_s * 1000) / n_samples, 4),
            "Throughput (samples/s)": round(n_samples / mean_s, 1),
        })
    df_time = pd.DataFrame(rows)
    print(f"\n{'='*95}\n INFERENCE TIME BENCHMARK ({n_runs} runs)\n{'='*95}")
    print(df_time.to_string(index=False))
    return df_time

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

rnn_label = f"4. Bi{best_rnn_cfg['rnn_type']} + Self-Attn"
cnn_label = "5. TextCNN"

df_train = build_evaluation_table({
    "1. Majority Baseline": (majority_clf, X_train_svd),
    f"2. LogReg TF-IDF+SVD (C={best_c})": (lr_svd, X_train_svd),
    f"3. MLP Word2Vec {best_mlp_cfg}": (best_mlp_model, X_train_w2v),
    rnn_label: (best_rnn_model, X_train_seq),
    cnn_label: (best_cnn_model, X_train_seq),
}, y_train, "Training")

df_val = build_evaluation_table({
    "1. Majority Baseline": (majority_clf, X_val_svd),
    f"2. LogReg TF-IDF+SVD (C={best_c})": (lr_svd, X_val_svd),
    f"3. MLP Word2Vec {best_mlp_cfg}": (best_mlp_model, X_val_w2v),
    rnn_label: (best_rnn_model, X_val_seq),
    cnn_label: (best_cnn_model, X_val_seq),
}, y_val, "Development")

test_models = {
    "1. Majority Baseline": (majority_clf, X_test_svd),
    f"2. LogReg TF-IDF+SVD (C={best_c})": (lr_svd, X_test_svd),
    f"3. MLP Word2Vec {best_mlp_cfg}": (best_mlp_model, X_test_w2v),
    rnn_label: (best_rnn_model, X_test_seq),
    cnn_label: (best_cnn_model, X_test_seq),
}
df_test = build_evaluation_table(test_models, y_test, "Test")
df_bench = benchmark_inference(test_models, n_runs=5, warmup=1)

# ==================================================================================================
# 9. Final Plots (Loss Curves + BiRNN vs TextCNN + Scores vs Time)
# ==================================================================================================
epochs_range = range(1, EPOCHS + 1)

# Plot 1: Individual Loss Curves (side-by-side)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)

axes[0].plot(epochs_range, best_rnn_hist[0], label="Training Loss")
axes[0].plot(epochs_range, best_rnn_hist[1], label="Development Loss")
axes[0].set_title(f"Bi{best_rnn_cfg['rnn_type']} + Self-Attention: Loss per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].grid(True, linestyle="--", alpha=0.6)
axes[0].legend()

axes[1].plot(epochs_range, best_cnn_hist[0], label="Training Loss")
axes[1].plot(epochs_range, best_cnn_hist[1], label="Development Loss")
axes[1].set_title(f"TextCNN {best_cnn_cfg['kernel_sizes']}: Loss per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].grid(True, linestyle="--", alpha=0.6)
axes[1].legend()

plt.tight_layout()
plt.show()

# Plot 2: Direct Loss Overlay (BiRNN vs TextCNN)
plt.figure(figsize=(7.5, 4.5))
plt.plot(epochs_range, best_rnn_hist[0], linestyle="--", alpha=0.7, label=f"Bi{best_rnn_cfg['rnn_type']} Train Loss")
plt.plot(epochs_range, best_rnn_hist[1], linewidth=2, label=f"Bi{best_rnn_cfg['rnn_type']} Dev Loss")
plt.plot(epochs_range, best_cnn_hist[0], linestyle="--", alpha=0.7, label="TextCNN Train Loss")
plt.plot(epochs_range, best_cnn_hist[1], linewidth=2, label="TextCNN Dev Loss")
plt.title(f"Bi{best_rnn_cfg['rnn_type']} + Self-Attn vs TextCNN: Loss Curves")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

# Plot 3: Test Scores, Inference Time, and Deep Model Training Time
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
short_names = [name.split(". ", 1)[-1] for name in df_test["Classifier"]]
x = np.arange(len(short_names))
width = 0.36

# (a) Macro F1 & Macro PR-AUC
axes[0].bar(x - width/2, df_test["Macro F1"], width, label="Macro F1")
axes[0].bar(x + width/2, df_test["Macro PR-AUC"], width, label="Macro PR-AUC")
axes[0].set_title("Test Set Scores")
axes[0].set_ylabel("Score")
axes[0].set_ylim(0, 1.0)
axes[0].set_xticks(x)
axes[0].set_xticklabels(short_names, rotation=22, ha="right")
axes[0].grid(axis="y", linestyle="--", alpha=0.6)
axes[0].legend()

# (b) Test Inference Time (ms)
bars_inf = axes[1].bar(x, df_bench["Mean Time (ms)"], yerr=df_bench["Std (ms)"], capsize=4, color="tab:orange", alpha=0.85)
axes[1].set_title("Test Inference Time (Lower = Faster)")
axes[1].set_ylabel("Mean Time (ms)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(short_names, rotation=22, ha="right")
axes[1].grid(axis="y", linestyle="--", alpha=0.6)
for bar, val in zip(bars_inf, df_bench["Mean Time (ms)"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}ms", ha="center", va="bottom", fontsize=8)

# (c) Training Time (MLP vs BiRNN vs TextCNN)
train_labels = ["MLP\n(25 ep)", f"Bi{best_rnn_cfg['rnn_type']}+Attn\n({EPOCHS} ep)", f"TextCNN\n({EPOCHS} ep)"]
train_vals = [best_mlp_time, best_rnn_time, best_cnn_time]
bars_tr = axes[2].bar(train_labels, train_vals, color=["tab:green", "tab:blue", "tab:red"], alpha=0.85)
axes[2].set_title("Total Training Time (Best Config)")
axes[2].set_ylabel("Seconds")
axes[2].grid(axis="y", linestyle="--", alpha=0.6)
for bar, val in zip(bars_tr, train_vals):
    axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}s", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.show()
