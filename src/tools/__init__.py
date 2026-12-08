from tools.web_search import WebSearch
from tools.web_visit import WebVisit
from tools.product_search import ProductSearch
from tools.product_view import ProductView
from tools.mem_semantic_search import MemKeywordSearch, MemSemanticSearch
from tools.mem_view import MemView
from tools.mem_summarize_by_date import MemSummarizeByDate
from tools.finish_without_purchase import FinishWithoutPurchase
from tools.recommend_product import RecommendProduct


ONE_STAGE_TOOL_NAMES = (
    "mem_semantic_search",
    "mem_keyword_search",
    "mem_view",
    "mem_summarize_by_date",
    "product_search",
    "product_view",
    RecommendProduct.name,
    FinishWithoutPurchase.name,
)


all_tools = [
    WebSearch,
    WebVisit,
    ProductSearch,
    ProductView,
    MemSemanticSearch,
    MemKeywordSearch,
    MemView,
    MemSummarizeByDate,
    RecommendProduct,
    FinishWithoutPurchase,
]
