**Grounded RAG Q&A**

**Video Demo: https://youtu.be/MqFtylztYno**

**Description:**

Grounded RAG Q&A is a command-line program that answers questions about a piece of text using only that text. The user pastes in some text, asks a question about it, and the program returns an answer drawn from the parts of the text that are relevant to the question. If nothing in the text is relevant, the program says so instead of guessing.

Large language models are good at producing fluent answers, but they will also answer from their own general knowledge or invent details when they do not know something. This project uses a small retrieval-augmented generation (RAG) pipeline to limit that. Before the language model sees the question, the program finds the parts of the text that actually relate to it, and the model is instructed to answer from those parts alone.

**How to run it**

Install the dependencies with pip install -r requirements.txt.
Set a Gemini API key in your terminal with export GEMINI_API_KEY="your-key".
Run python project.py, paste your text at the first prompt, and type your question at the second.

The tests run with pytest test_project.py.

**How it works**


The program runs as a pipeline of five steps:

Chunk the text into overlapping pieces of 500 characters.
Embed the question and each chunk with Google's gemini-embedding-2 model, which turns each piece of text into a vector of numbers that represents its meaning.
Score each chunk by the cosine similarity between its vector and the question's vector.
Select the chunks whose score is high enough.
Answer with Google's gemini-3.5-flash model, which receives the question and the selected chunks along with an instruction to use nothing else.

**Files**


project.py contains the program:

main checks that the API key is set, reads the text and the question, and runs the pipeline.
chunk_document splits the text into 500-character chunks, each starting 450 characters after the previous one, so neighbouring chunks overlap by 50 characters. Text of 500 characters or fewer becomes a single chunk, and any leftover text at the end becomes a final, shorter chunk.
get_embedding sends a piece of text to the Gemini embedding API and returns its vector.
calculate_similarity returns the cosine similarity of two vectors, or 0 if either vector has zero length.
select_relevant_chunks keeps every chunk scoring 0.72 or higher. If none do, it keeps the single best chunk scoring 0.50 or higher. If none of those exist either, it returns an empty list.
retrieve_relevant_chunks embeds the question and every chunk, scores each chunk, and passes the scores to select_relevant_chunks.
generate_answer returns a fixed "cannot be answered" message if no chunks were selected. Otherwise it builds a prompt from the question and the selected chunks and sends it to Gemini.

test_project.py contains pytest tests for the three functions that do not depend on the network. test_chunk_document checks texts shorter than, equal to and longer than the chunk size, including the shorter final chunk. test_calculate_similarity checks zero vectors, identical vectors (1), perpendicular vectors (0) and opposite vectors (-1). test_select_relevant_chunks checks the 0.72 threshold (including a score of exactly 0.72), multiple chunks passing at once, the fallback to the single best chunk above 0.50, and the case where nothing qualifies.

requirements.txt lists the three libraries the project installs: numpy for the vector maths, requests for the API calls and pytest for the tests.

**Design choices**


Chunk size and overlap. 500 characters is small enough for each chunk to cover one idea, which makes its embedding more focused, and large enough to keep a few sentences of context together. The 50-character overlap reduces the chance that a sentence cut at a chunk boundary is lost from both sides. I split by characters rather than by sentences or tokens to keep the chunking simple and easy to test, at the cost of sometimes cutting a word in half.

Cosine similarity. Cosine similarity compares the direction of two vectors and ignores their length, which is what matters when comparing the meaning of a long chunk with a short question. The function returns 0 for zero-length vectors to avoid dividing by zero.

Two thresholds and a fallback. A single threshold forces a trade-off: set it high and questions worded differently from the text get rejected, set it low and irrelevant chunks get through. Chunks above 0.72 are confident matches, and several can be used together. Below that, the fallback accepts only the single best chunk, and only if it scores at least 0.50. Anything lower is treated as unrelated, and the program answers that it cannot help without calling the language model at all, which saves an API call and removes any chance of an invented answer. I picked the values by hand and checked them against test questions, including questions the text does not answer and a question that has nothing to do with the text.

Answering only from the context. The system instruction tells the model to use only the chunks it is given and none of its own knowledge. In testing, when the text did not contain an answer, the model said so instead of guessing.

Checking the API key first. main checks for the key before asking for any input, so the user finds out immediately rather than after typing their text. The check is inside main and not at the top of the file, so importing project.py for the tests does not depend on the key being set.

**Limitations**

The text must not contain line breaks. input() reads only up to the first newline, so pasting multiple lines would cut off the text and feed the next line in as the question.
The program makes one API request per chunk, so very long texts are slow and can hit the API's rate limits.
The thresholds were tuned on a small set of examples and may need adjusting for other kinds of text.
