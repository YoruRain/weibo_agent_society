"""
定义了代理社会系统中的常量和基本数据结构
包含以下主要组件:
1. RelationType - 社交关系类型枚举类,定义了代理之间可能存在的关系类型(朋友、家人、同事等)
2. SocialRelation - 代理间社交关系的数据模型,包含源代理ID、目标代理ID、关系类型和关系强度
3. PROFILE_ATTRIBUTES - 代理个人档案属性字典,定义了代理的基本信息(姓名、性别、年龄等个人特征)
4. STATE_ATTRIBUTES - 代理状态属性字典,定义了代理的动态状态信息(位置、速度、活动等)
属性说明:
- PROFILE_ATTRIBUTES包含代理的静态特征,如个人信息、社会属性等
- STATE_ATTRIBUTES包含代理的动态特征,如运动状态、位置信息等
- 所有属性可根据具体应用场景进行调整
注意:
- 社交关系类型和属性字典的具体项目可能需要根据实际需求进行调整
- 代理状态包含基础属性和运动属性两大类

"""

from enum import Enum
from typing import Optional

from pycityproto.city.person.v2.motion_pb2 import Status
from pydantic import BaseModel, Field

__all__ = [
    "RelationType",
    "SocialRelation",
    "PROFILE_ATTRIBUTES",
    "STATE_ATTRIBUTES",
]


class RelationType(str, Enum):
    """
    The type of the relation.
    """
    # NOTE 这里的关系类型可能需要调整
    # 或许FOLLOWER和FOLLOWING就足够了
    FRIEND = "friend"
    FAMILY = "family"
    COLLEAGUE = "colleague"
    FOLLOWER = "follower"
    FOLLOWING = "following"


class SocialRelation(BaseModel):
    """
    Social relation between two agents.
    """

    source_id: Optional[int] = Field(
        default=None, description="The id of the source agent"
    )
    target_id: int = Field(..., description="The id of the target agent")
    kind: RelationType = Field(..., description="The type of the relation")
    strength: Optional[float] = Field(
        default=0.0, description="The strength of the relation", ge=0.0, le=1.0
    )

# NOTE 这里的属性可能需要调整
PROFILE_ATTRIBUTES = {
    "name": str(),
    "gender": str(),
    "age": float(),
    "education": str(),
    "skill": str(),
    "occupation": str(),
    "family_consumption": str(),
    "consumption": str(),
    "personality": str(),
    "income": float(),
    "currency": float(),
    "residence": str(),
    "race": str(),
    "city": str(),
    "religion": str(),
    "marriage_status": str(),
    "background_story": str(),
    "social_network": list[SocialRelation](),
    "status_summary": str(),
}

# NOTE 同样需要调整
STATE_ATTRIBUTES = {
    # base
    "id": -1,
    "attribute": dict(),
    "home": dict(),
    "work": dict(),
    "schedules": [],
    "vehicle_attribute": dict(),
    "bus_attribute": dict(),
    "pedestrian_attribute": dict(),
    "bike_attribute": dict(),
    # motion
    "status": Status.STATUS_UNSPECIFIED,
    "position": dict(),
    "v": float(),
    "direction": float(),
    "activity": str(),
    "l": float(),
    "survey_responses": list(),
}
