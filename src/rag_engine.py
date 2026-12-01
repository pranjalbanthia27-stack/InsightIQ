from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGEngine:

    def __init__(self, documents):
        self.documents = [
            str(doc).strip()
            for doc in documents
            if str(doc).strip()
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.vectors = None

        if self.documents:
            try:
                self.vectors = self.vectorizer.fit_transform(
                    self.documents
                )
            except ValueError:
                self.vectors = None

    def retrieve(self, question, top_k=3):

        if self.vectors is None or not question.strip():
            return []

        if top_k <= 0:
            return []

        query_vector = self.vectorizer.transform(
            [question]
        )

        scores = cosine_similarity(
            query_vector, self.vectors
        )[0]

        indices = scores.argsort()[::-1][:top_k]

        return [
            {
                "context": self.documents[i],
                "score": float(scores[i])
            }
            for i in indices
            if scores[i] > 0
        ]

    def get_relevant_context(self, question, top_k=3):

        results = self.retrieve(question, top_k)

        return "\n".join(
            item["context"] for item in results
        )