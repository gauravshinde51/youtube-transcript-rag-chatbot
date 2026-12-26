import streamlit as st
import base64
def get_base64(file_path):
    with open(file_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

bg_image = get_base64("assets/background.png")

page_bg = f"""
<style>
.stApp {{
    background-image:
        linear-gradient(rgba(0,0,0,0.70), rgba(0,0,0,0.85)),
        url("data:image/png;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}

</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    NoTranscriptFound,
    TranscriptsDisabled
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser


# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥"
)

st.title("🎥 YouTube RAG Chatbot")

youtube_url = st.text_input(
    "Enter YouTube URL"
)

question = st.text_input(
    "Ask a question about the video"
)


# ---------------- HELPER FUNCTIONS ---------------- #

def extract_video_id(url):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]

    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]

    return url


def format_docs(retrieved_docs):
    return "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )


# ---------------- MAIN APP ---------------- #

if st.button("Get Answer"):

    if not youtube_url:
        st.warning("Please enter a YouTube URL")
        st.stop()

    if not question:
        st.warning("Please enter a question")
        st.stop()

    try:

        # -------- Transcript Extraction -------- #

        with st.spinner("Fetching transcript..."):

            video_id = extract_video_id(
                youtube_url
            )

            api = YouTubeTranscriptApi()

            transcript_list = api.list(video_id)

            transcript = None

            # Prefer English, Hindi, Marathi
            for lang in ["en", "hi", "mr"]:

                try:
                    transcript = transcript_list.find_transcript(
                        [lang]
                    )
                    break

                except:
                    pass

            # Fallback: use first available transcript
            if transcript is None:
                transcript = next(
                    iter(transcript_list)
                )

            st.info(
                f"Transcript Language: {transcript.language}"
            )

            fetched_transcript = transcript.fetch()

            full_text = " ".join(
                chunk.text
                for chunk in fetched_transcript
            )

        # -------- Chunking -------- #

        with st.spinner("Creating chunks..."):

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.create_documents(
                [full_text]
            )

        # -------- Embeddings + FAISS -------- #

        with st.spinner("Creating embeddings..."):

            embeddings = OllamaEmbeddings(
                model="nomic-embed-text"
            )

            vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )

        # -------- LLM -------- #

        llm = ChatOllama(
            model="mistral",
            temperature=0.2
        )

        prompt = PromptTemplate(
            template="""
You are a helpful assistant.

Answer ONLY from the provided transcript context.

If the answer is not present in the transcript,
say "I don't know."

Answer in the SAME language as the user's question.

Examples:

Question in English -> Answer in English

Question in Hindi -> Answer in Hindi

Question in Marathi -> Answer in Marathi

Context:
{context}

Question:
{question}
""",
            input_variables=[
                "context",
                "question"
            ]
        )

        # -------- RAG Chain -------- #

        parallel_chain = RunnableParallel(
            {
                "context":
                retriever
                | RunnableLambda(format_docs),

                "question":
                RunnablePassthrough()
            }
        )

        parser = StrOutputParser()

        main_chain = (
            parallel_chain
            | prompt
            | llm
            | parser
        )

        # -------- Generate Answer -------- #

        with st.spinner("Generating answer..."):

            answer = main_chain.invoke(
                question
            )

        st.success("Answer Generated")

        st.write(answer)

    except NoTranscriptFound:

        st.error(
            "No transcript is available for this video."
        )

    except TranscriptsDisabled:

        st.error(
            "Transcripts are disabled for this video."
        )

    except Exception as e:

        st.error(
            f"Error: {str(e)}"
        )