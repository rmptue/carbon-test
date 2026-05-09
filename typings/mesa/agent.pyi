from typing import Any, Generic, TypeVar

from .model import Model

TModel = TypeVar("TModel", bound=Model)

class Agent(Generic[TModel]):
    unique_id: int
    model: TModel
    def __init__(self, model: TModel, *args: Any, **kwargs: Any) -> None: ...
