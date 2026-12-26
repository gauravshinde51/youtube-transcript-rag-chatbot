from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings,ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from youtube_transcript_api import YouTubeTranscriptApi

video_id = "Gfr50f6ZBvo"

api = YouTubeTranscriptApi()

transcript_list = api.list(video_id)

transcript = None

for language in ["en", "hi", "mr"]:
    try:
        transcript = transcript_list.find_transcript([language])
        break
    except:
        pass

# If none found, use the first available transcript
if transcript is None:
    transcript = next(iter(transcript_list))

fetched_transcript = transcript.fetch()

full_text = " ".join(
    chunk.text
    for chunk in fetched_transcript
)

print(full_text[:1000])

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)
chunks = splitter.create_documents([full_text])
#print(len(chunks))

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_documents(
    embedding=embeddings,
    documents=chunks
)
#print(vectorstore.index_to_docstore_id)

retriever = vectorstore.as_retriever(
    search_type = "similarity",
    search_kwarg ={"k":4}
)
#print(retriever.invoke("what is deepmind?"))

llm = ChatOllama(model="mistral",temperature=0.2)
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)
question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs = retriever.invoke(question)
#print(retrieved_docs)
context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
#print(context_text)

final_prompt = prompt.invoke({"context":context_text,"question":question})
#print(final_prompt)

answer = llm.invoke(final_prompt)
#print(answer.content)

#building a chain

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})
#print(parallel_chain.invoke("who is demis"))

parser= StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

#print(main_chain.invoke("Can you summarize the video"))


#python rag_using_langchain.py