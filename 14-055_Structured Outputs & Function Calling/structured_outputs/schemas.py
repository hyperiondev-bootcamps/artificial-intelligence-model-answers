from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

class Issue(StrictModel):
    summary: str = Field(min_length=1, description='Short description of the problem')
    category: Literal['network', 'software', 'hardware']

class Ticket(StrictModel):
    issue: Issue
    priority: Literal['low', 'medium', 'high']
    contact: str | None = None

class LookupArgs(StrictModel):
    ticket_id: int = Field(gt=0, description='Positive ticket identifier')

class AdviceArgs(StrictModel):
    category: Literal['network', 'software', 'hardware']
