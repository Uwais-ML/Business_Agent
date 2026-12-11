import os 
from tavily import TavilyClient
Client = TavilyClient(api_key = os.environ.get('TAVILY_API_KEY'))
DEFAULT_DEVOPS_DOMAINS = [
    "amazon.com",
    "google.com",
    "microsoft.com",
    "hostinger.com",
    "digitalocean.com",
    "cloudflare.com",
    "instances.vantage.sh",
    "thenewstack.io",
    "techcrunch.com",
    "theregister.com",
]
def search(query,num_results=5,default_domains=True):
    if default_domains:
        include_domains = DEFAULT_DEVOPS_DOMAINS
        response = Client.search(query=query,search_depth="advanced",include_domains=include_domains,
                max_results=num_results)
    else:
        response = Client.search(query=query,search_depth="advanced",
                max_results=num_results)
    return "\n\n---\n\n".join(
        f"Title: {r['title']}\nURL: {r['url']}\nContent: {r['content']}"
        for r in response.get("results", [])
    )
    