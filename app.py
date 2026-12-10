import re
import joblib
import tkinter as tk
from tkinter import messagebox
from scipy.sparse import hstack

# محاولة تحميل الـ Lemmatizer مع وجود بديل آمن عشان البرنامج ميهنجش في المناقشة
try:
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("testing")
    USE_LEMMA = True
except Exception:
    USE_LEMMA = False

# 1. تحميل الموديل الفائز وأدوات المعالجة المحفوظة
data = joblib.load("data/processed/preprocessed_data.joblib")
tfidf = data["tfidf"]
scaler = data["scaler"]
label_encoder = data["label_encoder"]
model = joblib.load("models/final_winner_model.joblib")

def clean_text(text: str) -> str:
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    words = text.split()
    if USE_LEMMA:
        words = [lemmatizer.lemmatize(w) for w in words if len(w) > 1]
    else:
        words = [w for w in words if len(w) > 1]
    return " ".join(words)

def predict_sentiment():
    raw_review = text_input.get("1.0", tk.END).strip()
    if not raw_review:
        messagebox.showwarning("Empty Input", "Please enter a product review first!")
        return

    cleaned = clean_text(raw_review)
    text_vec = tfidf.transform([cleaned])
    length_scaled = scaler.transform([[len(cleaned)]])
    features = hstack([text_vec, length_scaled])

    pred_idx = model.predict(features)[0]
    pred_label = label_encoder.inverse_transform([pred_idx])[0]
    probas = model.predict_proba(features)[0]

    color_map = {
        "Positive": "#16a34a",
        "Neutral": "#d97706",
        "Negative": "#dc2626"
    }

    result_label.config(
        text=f"Prediction: {pred_label.upper()}",
        fg=color_map.get(pred_label, "#111827")
    )

    prob_details = "   |   ".join(
        [f"{cls}: {prob * 100:.1f}%" for cls, prob in zip(label_encoder.classes_, probas)]
    )
    proba_label.config(text=prob_details)

def set_sample(sample_text: str):
    text_input.delete("1.0", tk.END)
    text_input.insert("1.0", sample_text)
    predict_sentiment()

# 2. تصميم واجهة التطبيق (GUI)
root = tk.Tk()
root.title("Product Review Sentiment Classifier - HNU ML Project")
root.geometry("620x430")
root.configure(bg="#f8fafc")
root.resizable(False, False)

tk.Label(
    root,
    text="Amazon Product Review Classifier",
    font=("Segoe UI", 16, "bold"),
    bg="#f8fafc",
    fg="#0f172a"
).pack(pady=(18, 4))

tk.Label(
    root,
    text="Enter a customer review below to classify its sentiment:",
    font=("Segoe UI", 10),
    bg="#f8fafc",
    fg="#475569"
).pack(pady=(0, 10))

text_input = tk.Text(
    root,
    height=6,
    width=65,
    font=("Segoe UI", 11),
    bd=1,
    relief="solid",
    padx=10,
    pady=8
)
text_input.pack(pady=5)

# أزرار أمثلة سريعة للتجربة أمام المعيد
samples_frame = tk.Frame(root, bg="#f8fafc")
samples_frame.pack(pady=8)

tk.Button(
    samples_frame, text="Sample Positive", font=("Segoe UI", 9),
    bg="#dcfce7", fg="#166534", relief="flat", padx=10, pady=4,
    command=lambda: set_sample("Amazing coffee! Rich flavor, fresh aroma, and fast delivery. Will definitely buy again.")
).grid(row=0, column=0, padx=6)

tk.Button(
    samples_frame, text="Sample Neutral", font=("Segoe UI", 9),
    bg="#fef3c7", fg="#92400e", relief="flat", padx=10, pady=4,
    command=lambda: set_sample("The packaging was okay and it arrived on time, though the taste is just average for the price.")
).grid(row=0, column=1, padx=6)

tk.Button(
    samples_frame, text="Sample Negative", font=("Segoe UI", 9),
    bg="#fee2e2", fg="#991b1b", relief="flat", padx=10, pady=4,
    command=lambda: set_sample("Terrible quality. The box arrived crushed, stale taste, and complete waste of money.")
).grid(row=0, column=2, padx=6)

tk.Button(
    root,
    text="Predict Sentiment",
    font=("Segoe UI", 12, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    relief="flat",
    padx=24,
    pady=8,
    cursor="hand2",
    command=predict_sentiment
).pack(pady=10)

result_label = tk.Label(
    root,
    text="Prediction: ---",
    font=("Segoe UI", 15, "bold"),
    bg="#f8fafc",
    fg="#334155"
)
result_label.pack(pady=(6, 2))

proba_label = tk.Label(
    root,
    text="",
    font=("Segoe UI", 10),
    bg="#f8fafc",
    fg="#475569"
)
proba_label.pack(pady=(0, 10))

root.mainloop()