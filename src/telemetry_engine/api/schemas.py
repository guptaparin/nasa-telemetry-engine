"""Request bodies and response shapes of the HTTP API (design §8)."""

from pydantic import BaseModel, Field, model_validator

from telemetry_engine.faults.inject import SEVERITIES, Mode

MAX_SPEED = 200  # frames per second


class SessionRequest(BaseModel):
    channel: str
    start: int = Field(ge=0)
    speed: float = Field(ge=1, le=MAX_SPEED)


class SessionCreated(BaseModel):
    session_id: str


class InjectRequest(BaseModel):
    mode: Mode
    severity: float

    @model_validator(mode="after")
    def severity_of_the_design(self) -> "InjectRequest":
        if self.severity not in SEVERITIES[self.mode]:
            raise ValueError(f"{self.mode.value} severity must be in {SEVERITIES[self.mode]}")
        return self


class Injected(BaseModel):
    mode: Mode
    severity: float
    starts_at: int


class Event(BaseModel):
    start: int
    end: int
    kind: str = Field(serialization_alias="class")


class Channel(BaseModel):
    id: str
    spacecraft: str
    split: str
    flat: bool
    length: int
    events: list[Event]


class Channels(BaseModel):
    channels: list[Channel]


class DataStatus(BaseModel):
    channels: int


class Health(BaseModel):
    status: str
    served_model: str
    config_sha256: str
    data: DataStatus
