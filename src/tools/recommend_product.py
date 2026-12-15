from tools.base import BaseTool
from util.shopping_rules import RECOMMEND_PRODUCT, RECOMMEND_PRODUCT_DESCRIPTION, RECOMMEND_PRODUCT_PARAMETERS


class RecommendProduct(BaseTool):
    name = RECOMMEND_PRODUCT
    description = RECOMMEND_PRODUCT_DESCRIPTION
    parameters = RECOMMEND_PRODUCT_PARAMETERS

    def execute(self, *, evidence, product_id, reason):
        return evidence.recommend_product(product_id, reason)
