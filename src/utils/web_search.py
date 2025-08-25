from langchain_tavily import TavilySearch


def search_web(query: str):
    search = TavilySearch(max=3)
    results = search.invoke(query)
    return results
