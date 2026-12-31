import chromadb
import re
import math

from collections import Counter

from app.embeddings.embedding_service import EmbeddingService


class RetrievalService:

    def __init__(
        self,
        top_k=3,
        candidate_multiplier=3,
        rrf_k=60,
        minimum_keyword_coverage=0.40
    ):

        self.embedding_service = EmbeddingService()

        self.top_k = top_k
        self.candidate_multiplier = candidate_multiplier
        self.rrf_k = rrf_k
        self.minimum_keyword_coverage = minimum_keyword_coverage

        self.client = chromadb.PersistentClient(
            path="./vector_store"
        )

        self.collection = self.client.get_collection(
            name="enterprise_documents"
        )

        # Common words that do not provide useful
        # enterprise document search information.

        self.stop_words = {

            "a", "an", "the",

            "is", "are", "was", "were", "be",
            "been", "being",

            "how", "what", "where", "when",
            "who", "why", "which",

            "can", "could", "would", "should",

            "do", "does", "did",

            "to", "of", "in", "on", "for",
            "and", "or", "by", "with", "from",

            "that", "this", "it", "as", "at",

            "i", "we", "you", "they",

            "their", "there", "through",

            "please", "explain", "tell", "me"
        }

    # --------------------------------------------------
    # Text preprocessing
    # --------------------------------------------------

    def tokenize(self, text):

        if not text:
            return []

        tokens = re.findall(
            r"\b[a-zA-Z0-9_-]+\b",
            text.lower()
        )

        return [
            token
            for token in tokens
            if token not in self.stop_words
        ]

    # --------------------------------------------------
    # Keyword coverage
    # --------------------------------------------------

    def calculate_keyword_coverage(
        self,
        query_tokens,
        document_tokens
    ):

        if not query_tokens:
            return 0.0

        query_terms = set(query_tokens)

        document_terms = set(document_tokens)

        matched_terms = query_terms.intersection(
            document_terms
        )

        return len(matched_terms) / len(query_terms)

    # --------------------------------------------------
    # BM25 calculation
    # --------------------------------------------------

    def calculate_bm25(
        self,
        query_tokens,
        document_tokens,
        document_frequency,
        average_document_length,
        total_documents,
        document_length
    ):

        k1 = 1.5
        b = 0.75

        term_frequencies = Counter(document_tokens)

        score = 0.0

        for term in set(query_tokens):

            frequency = term_frequencies.get(
                term,
                0
            )

            if frequency == 0:
                continue

            df = document_frequency.get(
                term,
                0
            )

            idf = math.log(
                1 + (
                    total_documents - df + 0.5
                ) / (
                    df + 0.5
                )
            )

            numerator = frequency * (k1 + 1)

            denominator = frequency + k1 * (
                1 - b + b * (
                    document_length / average_document_length
                )
            )

            score += (
                idf * numerator / denominator
            )

        return score

    # --------------------------------------------------
    # Keyword search using BM25
    # --------------------------------------------------

    def keyword_search(
        self,
        question,
        candidate_limit
    ):

        corpus = self.collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )

        documents = corpus["documents"]

        metadatas = corpus["metadatas"]

        ids = corpus["ids"]

        if not documents:
            return []

        query_tokens = self.tokenize(question)

        if not query_tokens:
            return []

        tokenized_documents = [

            self.tokenize(document)
            for document in documents

        ]

        total_documents = len(tokenized_documents)

        document_frequency = Counter()

        for tokens in tokenized_documents:

            for term in set(tokens):

                document_frequency[term] += 1

        document_lengths = [

            len(tokens)
            for tokens in tokenized_documents

        ]

        average_document_length = (

            sum(document_lengths) / total_documents

        )

        keyword_results = []

        for index, tokens in enumerate(
            tokenized_documents
        ):

            coverage = self.calculate_keyword_coverage(
                query_tokens,
                tokens
            )

            # Reject weak keyword matches.

            if coverage < self.minimum_keyword_coverage:
                continue

            score = self.calculate_bm25(

                query_tokens=query_tokens,

                document_tokens=tokens,

                document_frequency=document_frequency,

                average_document_length=average_document_length,

                total_documents=total_documents,

                document_length=document_lengths[index]

            )

            if score <= 0:
                continue

            keyword_results.append({

                "id": ids[index],

                "text": documents[index],

                "metadata": metadatas[index],

                "bm25_score": score,

                "keyword_coverage": round(
                    coverage,
                    4
                )

            })

        keyword_results.sort(
            key=lambda item: item["bm25_score"],
            reverse=True
        )

        return keyword_results[:candidate_limit]

    # --------------------------------------------------
    # Semantic vector retrieval
    # --------------------------------------------------

    def semantic_search(
        self,
        question,
        candidate_limit
    ):

        query_embedding = (
            self.embedding_service.generate_embedding(
                question
            )
        )

        results = self.collection.query(

            query_embeddings=[query_embedding],

            n_results=min(
                candidate_limit,
                self.collection.count()
            )

        )

        semantic_results = []

        for index in range(
            len(results["ids"][0])
        ):

            semantic_results.append({

                "id": results["ids"][0][index],

                "text": results["documents"][0][index],

                "metadata": results["metadatas"][0][index],

                "distance": results["distances"][0][index]

            })

        return semantic_results

    # --------------------------------------------------
    # Reciprocal Rank Fusion
    # --------------------------------------------------

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results
    ):

        fused_results = {}

        # Semantic ranking.

        for rank, document in enumerate(
            semantic_results,
            start=1
        ):

            document_id = document["id"]

            fused_results[document_id] = document.copy()

            fused_results[document_id]["semantic_rank"] = rank

            fused_results[document_id]["keyword_rank"] = None

            fused_results[document_id]["rrf_score"] = (
                1 / (self.rrf_k + rank)
            )

        # Keyword ranking.

        for rank, document in enumerate(
            keyword_results,
            start=1
        ):

            document_id = document["id"]

            if document_id in fused_results:

                fused_results[document_id]["keyword_rank"] = rank

                fused_results[document_id]["bm25_score"] = (
                    document["bm25_score"]
                )

                fused_results[document_id]["keyword_coverage"] = (
                    document["keyword_coverage"]
                )

                fused_results[document_id]["rrf_score"] += (
                    1 / (self.rrf_k + rank)
                )

            else:

                fused_results[document_id] = document.copy()

                fused_results[document_id]["semantic_rank"] = None

                fused_results[document_id]["keyword_rank"] = rank

                fused_results[document_id]["rrf_score"] = (
                    1 / (self.rrf_k + rank)
                )

                fused_results[document_id]["distance"] = None

        return list(fused_results.values())

    # --------------------------------------------------
    # Result reranking
    # --------------------------------------------------

    def rerank_results(self, fused_results):

        if not fused_results:
            return []

        max_bm25 = max(

            (
                document.get("bm25_score", 0)
                for document in fused_results
            ),

            default=0

        )

        for document in fused_results:

            distance = document.get("distance")

            if distance is not None:

                semantic_score = max(
                    0.0,
                    1 - (distance / 2)
                )

            else:

                semantic_score = 0.0

            bm25_score = document.get(
                "bm25_score",
                0
            )

            if max_bm25 > 0:

                normalized_bm25 = (
                    bm25_score / max_bm25
                )

            else:

                normalized_bm25 = 0.0

            rrf_score = document.get(
                "rrf_score",
                0
            )

            keyword_coverage = document.get(
                "keyword_coverage",
                0
            )

            document["semantic_score"] = round(
                semantic_score,
                4
            )

            document["normalized_bm25_score"] = round(
                normalized_bm25,
                4
            )

            document["rerank_score"] = round(

                (
                    0.50 * rrf_score
                    + 0.30 * semantic_score
                    + 0.20 * normalized_bm25
                ),

                6

            )

            document["keyword_coverage"] = keyword_coverage

        fused_results.sort(

            key=lambda item: item["rerank_score"],

            reverse=True

        )

        return fused_results

    # --------------------------------------------------
    # Main hybrid retrieval interface
    # --------------------------------------------------

    def search(self, question):

        candidate_limit = max(
            self.top_k * self.candidate_multiplier,
            10
        )

        # Step 1: Semantic retrieval.

        semantic_results = self.semantic_search(
            question,
            candidate_limit
        )

        # Step 2: Keyword retrieval.

        keyword_results = self.keyword_search(
            question,
            candidate_limit
        )

        # Step 3: Result fusion.

        fused_results = self.reciprocal_rank_fusion(
            semantic_results,
            keyword_results
        )

        # Step 4: Reranking.

        reranked_results = self.rerank_results(
            fused_results
        )

        # Step 5: Return final Top-K.

        return reranked_results[:self.top_k]