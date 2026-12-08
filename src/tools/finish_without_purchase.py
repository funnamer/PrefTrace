from tools.base import BaseTool
from util.shopping_rules import (
    FINISH_WITHOUT_PURCHASE, FINISH_WITHOUT_PURCHASE_DESCRIPTION, FINISH_WITHOUT_PURCHASE_PARAMETERS,
)


class FinishWithoutPurchase(BaseTool):
    name = FINISH_WITHOUT_PURCHASE
    description = FINISH_WITHOUT_PURCHASE_DESCRIPTION
    parameters = FINISH_WITHOUT_PURCHASE_PARAMETERS

    def execute(self, *, evidence, reason):
        return evidence.finish_without_purchase(reason)
