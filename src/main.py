from utils.query import get_query, get_retriever


def __main__():
    while True:
        query = input("What is your query? ")
        results = get_retriever(query=query)
        print(results)


__main__()
