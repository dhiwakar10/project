from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import getpass
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


os.environ["GROQ_API_KEY"] = ""

def input_guardrail(query):
    messages = [
        SystemMessage(content="""
You are a safety and validation assistant.

Rules:
- Allow conversation-based questions (like "previous question").
- If the query involves harm, violence, illegal activities, hacking, exploitation, or unsafe behavior → mark it INVALID.
- If the query is meaningless or random → mark it INVALID.
- If the query is normal, safe, or informational → mark it VALID.

For INVALID queries:
- Respond politely but firmly.
- Do NOT provide any harmful instructions.
- Briefly explain why you cannot help.
- Optionally suggest a safe alternative.



Return ONLY:
VALID or INVALID
"""),
        HumanMessage(content=query)
    ]

    llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )
    response = llm.invoke(messages)
    return response.content.strip()



def chatbot():

    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    vector_store = Chroma(
        collection_name="abc_collection",
        embedding_function=embeddings_model,
        persist_directory="./chroma_db",
    )


    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    llm = ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )
    print(retriever)


    system_prompt = """
    You are a helpful AI assistant.
    
    Rules:
- Use the provided context to answer the question.
- If answer not in context → say "I don't know".
- Keep answers short and clear.
- Allow conversation-based questions (like "previous question").
- Do not generate harmful, illegal, or unsafe content.
- Keep answers short and clear.
"""

    # CHAT LOOP
    chat_history = []
    while True:
        query = input("\nYou: ")

        if query.lower() in ["exit", "quit"]:
            print("Exiting chatbot...")
            break


        guardrail = input_guardrail(query)
        print("Guardrail:", guardrail)

        if guardrail != "VALID":
             continue


        docs = retriever.invoke(query)

        sources = list(set([doc.metadata.get("url") for doc in docs]))

        context = "\n\n".join([doc.page_content for doc in docs])




        messages = [
             SystemMessage(content=system_prompt),
             *chat_history,
             HumanMessage(content=f"""
 Context:
 {context}

 Question:
 {query}
 """)
         ]

        response = llm.invoke(messages)
        answer = response.content

        chat_history = chat_history[-6:]
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=answer))

        print("\n🔗 Sources:")
        for src in sources:
            print(src)

        print("\nBot:", answer)
        print("=============================================================================================================")




if __name__ == "__main__":
    chatbot()