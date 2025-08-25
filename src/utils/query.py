import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.runnables.history import RunnableWithMessageHistory
from .history import get_session_history

load_dotenv()
embedding = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embedding
)
chroma_vector_store = Chroma(
    collection_name="unapologetic_cookbook",
    embedding_function=embedding,
    persist_directory="../../chroma/chroma_db"
)


def get_query(query: str, k: int = 1):
    results = vector_store.similarity_search(
        query=query,
        k=k
    )

    return "\n".join(str(result) for result in results)


def get_retriever(query: str):
    system_prompt = (
        f"{os.environ["SYSTEM_PROMPT"]}" +
        ", you also have this context: {context}"
    )

    retriever = chroma_vector_store.as_retriever()
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        max_tokens=1000,
    )

    contextualized_q_system_propt = (
        "Respond according chat history and the last user question"
        "If it's not in the chat history or context, DO NOT answer the question"
        "Always respond in a kind and professional manner to the user's question"
    )

    contextualized_q_propt = ChatPromptTemplate.from_messages([
        ("system", contextualized_q_system_propt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=retriever,
        prompt=contextualized_q_propt
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])

    question_answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=qa_prompt
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain
    )

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    return conversational_rag_chain.invoke(
        {"input": query},
        config={
            "configurable": {
                "session_id": "123"
            }
        }
    )["answer"]
