import numpy as np
import requests
import os
import sys

def main():
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Gemini API key is missing. Please export GEMINI_API_KEY.")


    context = input("Enter or paste the text you want to use as context: ")
    question = input("Enter the question you want to ask based on the context: ")

    chunks = list(chunk_document(context))

    relevant_chunks = retrieve_relevant_chunks(chunks, question)

    answer = generate_answer(question, relevant_chunks)

    print(answer)


def chunk_document(text):
    CHUNK_SIZE = 500
    OVERLAP = 50

    step = CHUNK_SIZE - OVERLAP

    if len(text) <= CHUNK_SIZE:
        yield text
        return

    for i in range(0, len(text) - CHUNK_SIZE + 1, step):
        yield text[i:i + CHUNK_SIZE]
        if (i + step) > (len(text) - CHUNK_SIZE + 1) and ((i + CHUNK_SIZE) < len(text)):
            yield text[i + step:len(text)]


def get_embedding(text):
    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent",
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": os.environ.get("GEMINI_API_KEY")},
        json={
            "model": "models/gemini-embedding-2",
            "content": {
                "parts": [{
                    "text": text
                }]
            }
        }
    )

    response_json = response.json()
    values = response_json["embedding"]["values"]

    return values


def calculate_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    if (norm_a > 0) and (norm_b > 0):
        similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)
    else:
        similarity = 0
    return similarity


def select_relevant_chunks(scored_chunks):
    # We are given a list of (chunk, score) pairs
    passing_chunks = []

    for chunk in scored_chunks:
        if chunk[1] >= 0.72:
            passing_chunks.append(chunk[0])

    if len(passing_chunks) == 0:
        highest_score = 0
        for chunk in scored_chunks:
            if chunk[1] >= 0.50 and chunk[1] > highest_score:
                if len(passing_chunks) != 0:
                    passing_chunks[0] = chunk[0]
                    highest_score = chunk[1]
                else:
                    passing_chunks.append(chunk[0])
                    highest_score = chunk[1]

    return passing_chunks


def retrieve_relevant_chunks(chunks, question):

    question_embedding = get_embedding(question)

    chunks_embeddings = []

    for chunk in chunks:
        chunks_embeddings.append(get_embedding(chunk))

    chunks_scores = []

    for i in range(len(chunks_embeddings)):
        similarity = calculate_similarity(chunks_embeddings[i], question_embedding)
        chunks_scores.append((chunks[i], similarity))

    result = select_relevant_chunks(chunks_scores)

    return result


def generate_answer(question, context):
    if len(context) < 1:
        return "Your question cannot be answered using the text provided. No relevant information found."

    context_text = ""

    for chunk in context:
        context_text += f"{chunk}\n"

    prompt = f"Here's the question you need to answer: {question}.\nThe user gave a whole text as context. Here are only the chunks extracted from that text which have context matching the question itself:\n {context_text}.\n The chunks which were irrelevant were not included."

    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent",
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": os.environ.get("GEMINI_API_KEY")},
        json={
            "system_instruction": {
                "parts": [
                    {
                        "text": "You have to follow my explicit instruction: answer only using the context I am providing, do not use anything outside of it, not even your own knowledge or any information from the web. In other words, assume that you have zero knowledge and context apart from the context I am giving you."
                    }
                ]
            },
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ]
        }
    )

    return response.json()["candidates"][0]["content"]["parts"][0]["text"]


if __name__ == "__main__":
    main()
