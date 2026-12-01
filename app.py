
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from pathlib import Path

from src.rnn_preprocessing import data_preprocessing


# Настройки
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

EMBEDDING_DIM = 64
HIDDEN_SIZE = 32
SEQ_LEN = 32
PAD_IDX = 0


# Загружаем словарь и эмбеддинги
with open(MODEL_DIR / "vocab_to_int.pkl", "rb") as f:
    vocab_to_int = pickle.load(f)

embedding_matrix = torch.load(
    MODEL_DIR / "embedding_matrix.pth",
    map_location=DEVICE,
    weights_only=True
)

VOCAB_SIZE = len(vocab_to_int) + 1

# Слой Word2Vec
embedding_layer = nn.Embedding.from_pretrained(
    embedding_matrix,
    freeze=True
)


# Bahdanau Attention
class ConcatAttention(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()

        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_v = nn.Linear(hidden_size, 1, bias=False)
        self.tanh = nn.Tanh()

    def forward(self, lstm_outputs, final_hidden):
        keys = self.W_k(lstm_outputs)
        query = self.W_q(final_hidden).unsqueeze(1)

        scores = self.W_v(
            self.tanh(keys + query)
        ).squeeze(-1)

        att_weights = F.softmax(scores, dim=1)

        context = torch.bmm(
            lstm_outputs.transpose(1, 2),
            att_weights.unsqueeze(2)
        ).squeeze(-1)

        return context, att_weights


# Модель Word2Vec + Attention
class LSTMConcatAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = embedding_layer

        self.lstm = nn.LSTM(
            EMBEDDING_DIM,
            HIDDEN_SIZE,
            batch_first=True
        )

        self.attn = ConcatAttention(HIDDEN_SIZE)

        self.clf = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 128),
            nn.Dropout(),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        embeddings = self.embedding(x)
        outputs, (h_n, _) = self.lstm(embeddings)

        att_hidden, att_weights = self.attn(
            outputs,
            h_n.squeeze(0)
        )

        out = self.clf(att_hidden)
        return out, att_weights


# Модель Trainable Embedding + Attention
class LSTMTrainableAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM
        )

        self.lstm = nn.LSTM(
            EMBEDDING_DIM,
            HIDDEN_SIZE,
            batch_first=True
        )

        self.attn = ConcatAttention(HIDDEN_SIZE)

        self.clf = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 128),
            nn.Dropout(),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        embeddings = self.embedding(x)
        outputs, (h_n, _) = self.lstm(embeddings)

        att_hidden, att_weights = self.attn(
            outputs,
            h_n.squeeze(0)
        )

        out = self.clf(att_hidden)
        return out, att_weights


# Загружаем обученные модели
@st.cache_resource
def load_models():

    model_word2vec = LSTMConcatAttention().to(DEVICE)

    model_word2vec.load_state_dict(
        torch.load(
            MODEL_DIR / "word2vec_attention.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model_word2vec.eval()

    model_trainable = LSTMTrainableAttention().to(DEVICE)

    model_trainable.load_state_dict(
        torch.load(
            MODEL_DIR / "trainable_attention.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model_trainable.eval()

    return model_word2vec, model_trainable


model_word2vec, model_trainable = load_models()


# Преобразуем отзыв в последовательность чисел
def text_to_tensor(text):

    text = data_preprocessing(text)
    words = text.split()

    tokens = [
        vocab_to_int.get(word, PAD_IDX)
        for word in words
    ]

    tokens = tokens[:SEQ_LEN]

    tokens += [PAD_IDX] * (SEQ_LEN - len(tokens))

    return torch.tensor(
        [tokens],
        dtype=torch.long,
        device=DEVICE
    )


# Предсказание
def predict_sentiment(text, model):

    x = text_to_tensor(text)

    with torch.no_grad():
        output, attention = model(x)

        probability = torch.sigmoid(output).item()

    return probability, attention


# Интерфейс Streamlit
st.set_page_config(
    page_title="Анализ тональности отзывов",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Анализ тональности отзывов")

st.write(
    "Введите отзыв на английском языке, "
    "и модель определит его тональность."
)

selected_model = st.sidebar.selectbox(
    "Выберите модель",
    [
        "LSTM + Word2Vec + Bahdanau Attention",
        "LSTM + Trainable Embedding + Bahdanau Attention"
    ]
)

review = st.text_area(
    "Введите отзыв:",
    height=180,
    placeholder="This movie was amazing..."
)

if st.button("Определить тональность"):

    if not review.strip():
        st.warning("Введите текст отзыва.")

    else:
        if selected_model == "LSTM + Word2Vec + Bahdanau Attention":
            model = model_word2vec
        else:
            model = model_trainable

        probability, attention = predict_sentiment(
            review,
            model
        )

        st.subheader("Результат")

        if probability >= 0.5:
            st.success("Положительный отзыв 😊")
        else:
            st.error("Отрицательный отзыв 😞")

        st.write(
            f"Вероятность положительного класса: "
            f"{probability:.2%}"
        )
