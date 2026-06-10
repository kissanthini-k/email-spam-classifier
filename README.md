# 📧 Email Spam Classifier

A simple machine learning project that classifies email messages as **Spam** or **Not Spam** using the Multinomial Naive Bayes algorithm, with a clean Tkinter GUI.

---

## 🚀 Features

- **No external dataset needed** — uses a built-in synthetic dataset of 40 emails
- **Multinomial Naive Bayes** — fast and effective for text classification
- **Bag-of-Words vectorization** via `CountVectorizer`
- **Tkinter GUI** — modern dark-themed interface with confidence score and progress bar

---

## 🖥️ Screenshot

> Type or paste any email message and click **Classify** to see the result instantly.

---

## 🛠️ Requirements

- Python 3.7+
- `scikit-learn`

Install dependencies:

```bash
pip install scikit-learn
```

> `tkinter` is built into Python — no extra install needed.

---

## ▶️ How to Run

```bash
python spam_classifier.py
```

---

## 🧠 How It Works

| Step | Detail |
|------|--------|
| **Dataset** | 40 hand-crafted emails (20 spam, 20 not spam) |
| **Vectorizer** | `CountVectorizer` converts text to word-count vectors |
| **Algorithm** | `MultinomialNB` trains on 80% of the data |
| **Prediction** | Returns label + confidence probability |

---

## 📁 Project Structure

```
ML algorithms/
├── spam_classifier.py   # Main application (model + GUI)
├── .gitignore
└── README.md
```

---

## 📌 Possible Improvements

- Load emails from a real dataset (e.g., [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset))
- Try other algorithms: Logistic Regression, SVM
- Save and load the trained model using `joblib`
- Classify emails from `.txt` or `.csv` files
