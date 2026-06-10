"""
Email Spam Classifier
---------------------
Algorithm : Multinomial Naive Bayes  (ideal for text / bag-of-words data)
Dataset   : Built-in synthetic dataset (no external file needed)
GUI       : Tkinter
"""

import tkinter as tk
from tkinter import ttk, messagebox

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── 1. Built-in synthetic dataset ──────────────────────────────────────────────
EMAILS = [
    # SPAM (label = 1)
    ("Win a free iPhone now! Click here to claim your prize", 1),
    ("Congratulations! You have been selected for a $1000 gift card", 1),
    ("URGENT: Your bank account has been compromised. Verify now", 1),
    ("Get rich quick! Make $5000 from home every week", 1),
    ("Buy cheap Viagra online, no prescription needed", 1),
    ("You won the lottery! Send your details to claim $500,000", 1),
    ("Limited offer: 90% discount on all luxury brands today only", 1),
    ("FREE credit score! No credit card required. Sign up now", 1),
    ("Hot singles in your area want to meet you tonight", 1),
    ("Earn money fast by working from home, no experience needed", 1),
    ("Click to enlarge and satisfy your partner tonight", 1),
    ("Your PayPal account is suspended. Verify immediately", 1),
    ("Amazing weight loss pill — lose 30 lbs in 30 days guaranteed", 1),
    ("Investment opportunity: 300% returns in 2 weeks, risk free", 1),
    ("Claim your free vacation package, you are our lucky winner", 1),
    ("Discount medications shipped worldwide, no prescription", 1),
    ("You have pending messages, click to unlock your reward", 1),
    ("Act now! Special deal expires in 1 hour for selected users", 1),
    ("Increase your credit score instantly with this secret method", 1),
    ("Nigerian prince needs your help transferring $10 million", 1),

    # NOT SPAM (label = 0)
    ("Hi, can we schedule a meeting for tomorrow afternoon?", 0),
    ("Please find attached the quarterly report for your review", 0),
    ("Reminder: your dentist appointment is on Friday at 3 PM", 0),
    ("Thanks for your order, it will arrive in 3-5 business days", 0),
    ("Your monthly bank statement is now available online", 0),
    ("The team lunch is moved to Wednesday at noon", 0),
    ("Could you please review my pull request when you have time?", 0),
    ("Here are the meeting notes from today's standup", 0),
    ("Happy birthday! Hope you have a wonderful day", 0),
    ("Please submit your timesheet by end of Friday", 0),
    ("Your subscription to Netflix has been renewed successfully", 0),
    ("The project deadline has been extended to next Monday", 0),
    ("Just checking in to see how you are doing", 0),
    ("Can you share the slides from the presentation yesterday?", 0),
    ("Your flight confirmation: departure at 6 AM on June 15", 0),
    ("We would love to hear your feedback on our service", 0),
    ("The new software update is ready for installation", 0),
    ("Invitation: John's farewell party this Friday at 6 PM", 0),
    ("Please reset your password using the link below", 0),
    ("Your package has been delivered to the front door", 0),
]

texts  = [e[0] for e in EMAILS]
labels = [e[1] for e in EMAILS]

# ── 2. Train the model ──────────────────────────────────────────────────────────
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))


# ── 3. Prediction helper ────────────────────────────────────────────────────────
def predict_email(text: str):
    """Return (label_str, confidence_pct)."""
    vec  = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    conf = max(prob) * 100
    return ("SPAM" if pred == 1 else "NOT SPAM"), conf


# ── 4. Tkinter GUI ──────────────────────────────────────────────────────────────
class SpamClassifierApp(tk.Tk):
    # Color palette
    BG        = "#1e1e2e"
    CARD      = "#2a2a3e"
    ACCENT    = "#7c5cbf"
    SPAM_CLR  = "#e05260"
    HAM_CLR   = "#3ecf8e"
    TEXT_CLR  = "#cdd6f4"
    MUTED     = "#6c7086"

    def __init__(self):
        super().__init__()
        self.title("Email Spam Classifier")
        self.geometry("680x520")
        self.resizable(False, False)
        self.configure(bg=self.BG)
        self._build_ui()

    # ── UI construction ──────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=self.ACCENT, pady=14)
        hdr.pack(fill="x")

        tk.Label(
            hdr, text="✉  Email Spam Classifier",
            font=("Segoe UI", 18, "bold"),
            bg=self.ACCENT, fg="white"
        ).pack()

        tk.Label(
            hdr,
            text=f"Naive Bayes  •  Training accuracy: {accuracy*100:.1f}%",
            font=("Segoe UI", 9),
            bg=self.ACCENT, fg="#ddd"
        ).pack()

        # ── Input card ────────────────────────────────────────────────────────
        card = tk.Frame(self, bg=self.CARD, padx=20, pady=16)
        card.pack(fill="x", padx=24, pady=(20, 10))

        tk.Label(
            card, text="Paste or type an email message:",
            font=("Segoe UI", 10, "bold"),
            bg=self.CARD, fg=self.TEXT_CLR, anchor="w"
        ).pack(fill="x", pady=(0, 6))

        self.text_box = tk.Text(
            card, height=7,
            font=("Segoe UI", 10),
            bg="#12121e", fg=self.TEXT_CLR,
            insertbackground=self.TEXT_CLR,
            relief="flat", bd=0,
            wrap="word"
        )
        self.text_box.pack(fill="x")
        self.text_box.insert("1.0", "Type your email message here…")
        self.text_box.bind("<FocusIn>",  self._clear_placeholder)
        self.text_box.bind("<FocusOut>", self._restore_placeholder)

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(self, bg=self.BG)
        btn_frame.pack(pady=8)

        classify_btn = tk.Button(
            btn_frame, text="🔍  Classify",
            font=("Segoe UI", 11, "bold"),
            bg=self.ACCENT, fg="white",
            activebackground="#9b7fdf", activeforeground="white",
            relief="flat", bd=0, padx=24, pady=8,
            cursor="hand2",
            command=self._classify
        )
        classify_btn.pack(side="left", padx=(0, 10))

        clear_btn = tk.Button(
            btn_frame, text="✖  Clear",
            font=("Segoe UI", 11),
            bg=self.CARD, fg=self.TEXT_CLR,
            activebackground="#3a3a50", activeforeground="white",
            relief="flat", bd=0, padx=20, pady=8,
            cursor="hand2",
            command=self._clear
        )
        clear_btn.pack(side="left")

        # ── Result area ───────────────────────────────────────────────────────
        res_card = tk.Frame(self, bg=self.CARD, padx=20, pady=16)
        res_card.pack(fill="x", padx=24, pady=(4, 0))

        tk.Label(
            res_card, text="Result",
            font=("Segoe UI", 10, "bold"),
            bg=self.CARD, fg=self.MUTED
        ).pack(anchor="w")

        self.result_label = tk.Label(
            res_card, text="—",
            font=("Segoe UI", 28, "bold"),
            bg=self.CARD, fg=self.MUTED
        )
        self.result_label.pack(pady=(4, 0))

        self.conf_label = tk.Label(
            res_card, text="",
            font=("Segoe UI", 10),
            bg=self.CARD, fg=self.MUTED
        )
        self.conf_label.pack()

        # Progress bar (confidence)
        self.conf_bar = ttk.Progressbar(res_card, length=580, maximum=100)
        self.conf_bar.pack(fill="x", pady=(8, 0))

        # ── Footer ────────────────────────────────────────────────────────────
        tk.Label(
            self,
            text="Algorithm: Multinomial Naive Bayes  |  Vectorizer: Bag-of-Words",
            font=("Segoe UI", 8), bg=self.BG, fg=self.MUTED
        ).pack(side="bottom", pady=10)

        # Style the progress bar
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "TProgressbar",
            troughcolor=self.BG,
            background=self.ACCENT,
            thickness=10
        )

    # ── Event handlers ───────────────────────────────────────────────────────
    PLACEHOLDER = "Type your email message here…"

    def _clear_placeholder(self, _event):
        if self.text_box.get("1.0", "end-1c") == self.PLACEHOLDER:
            self.text_box.delete("1.0", "end")

    def _restore_placeholder(self, _event):
        if not self.text_box.get("1.0", "end-1c").strip():
            self.text_box.insert("1.0", self.PLACEHOLDER)

    def _classify(self):
        text = self.text_box.get("1.0", "end-1c").strip()
        if not text or text == self.PLACEHOLDER:
            messagebox.showwarning("Empty Input", "Please enter an email message first.")
            return

        label, conf = predict_email(text)

        color = self.SPAM_CLR if label == "SPAM" else self.HAM_CLR
        icon  = "🚨" if label == "SPAM" else "✅"

        self.result_label.config(text=f"{icon}  {label}", fg=color)
        self.conf_label.config(
            text=f"Confidence: {conf:.1f}%", fg=color
        )

        style = ttk.Style(self)
        style.configure("TProgressbar", background=color)
        self.conf_bar["value"] = conf

    def _clear(self):
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", self.PLACEHOLDER)
        self.result_label.config(text="—", fg=self.MUTED)
        self.conf_label.config(text="")
        self.conf_bar["value"] = 0


# ── 5. Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = SpamClassifierApp()
    app.mainloop()
