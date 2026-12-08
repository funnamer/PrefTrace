import ujson as json


class BaseTool:
    name: str
    description: str
    parameters: dict[str, str]

    def execute(self, **kwargs):
        raise NotImplementedError()

    def to_openai_tool(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
    def to_qwen3_string(self):
        return json.dumps(self.to_openai_tool())

    def to_string(self):
        return f"Name: {self.name}\nDescription: {self.description}\nParameters: {json.dumps(self.parameters)}"
