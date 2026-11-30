"""Input contract for 游泳接力交棒复盘取景."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-swim-relieff'
TITLE = '游泳接力交棒复盘取景'
METHOD = 'ReliefF 特征选择'
TEAM = '清浦区竞技游泳队四名教练的接力录像组'
WORKFLOW = '每次交棒同时采集触壁板和出发端影像，教练复核提前、合拍和偏晚起跳。全量标注要逐帧读取，单看全队相关性容易抵消提前和偏晚的差异，换泳道后单一取景经验也难复用。'
DOWNSTREAM = '把能区分交棒类型的录像字段和留队员测试结果交给录像组，再按看带工时选下一堂训练必记字段。'
RESOURCE = 'relay-exchange-trials'
SAMPLE_FILE = 'relay-video-exchange-r03.json'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    squad: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    lead_sync_ms: float = Field(ge=-300, le=300)
    stance_drift_cm: float = Field(ge=-40, le=40)
    arm_timing_ms: float = Field(ge=-400, le=400)
    body_angle_deg: float = Field(ge=0, le=120)
    light_index: float = Field(ge=0, le=100)
    splash_area: float = Field(ge=0, le=100)
    approach_speed_mps: float = Field(ge=0, le=5)
    outcome: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    neighbors: int = Field(6, ge=2, le=12)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
