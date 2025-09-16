"""
NOTE 可能需要大改，结合微博社区平台的特点
应该是一个用户往社区发消息，社区再分发给用户
或者用户直接发消息给用户？私信功能需不需要实现？
以及ray库在Windows环境下似乎不好使用，需要考虑其他方式

消息管理系统模块，用于处理代理之间的通信。
本模块包含以下主要组件:
- MessageKind: 消息类型枚举类，定义了不同种类的消息（代理聊天、用户聊天、AOI消息注册和取消等）
- Message: 消息数据模型，包含发送者ID、接收者ID、时间信息、消息类型、payload等字段
- Messager: 消息管理器类，负责消息的发送和接收流程
主要功能:
1. 消息的发送和接收管理
2. 消息队列维护(待发送消息和已接收消息)
3. 消息拦截器支持
4. 线程安全的消息操作
5. 各种通信通道的生成(代理聊天、用户调查、AOI等)
典型使用流程:
1. 初始化Messager实例
2. 设置消息拦截器(可选)
3. 通过send_message发送消息
4. 使用fetch_pending_messages获取待发送消息
5. 使用set_received_messages设置接收到的消息
6. 使用fetch_received_messages获取接收到的消息
技术特点:
- 使用asyncio实现异步操作
- 使用pydantic进行数据验证
- 支持Ray分布式框架
- 实现线程安全的消息处理

"""

import asyncio
from datetime import datetime
from enum import Enum
from typing import Optional

import ray
import ray.actor
from pydantic import BaseModel, Field

from ..logger import get_logger
from ..utils.decorators import lock_decorator

__all__ = [
    "MessageKind",
    "Message",
    "Messager",
]


class MessageKind(str, Enum):
    AGENT_CHAT = "agent-chat"
    USER_CHAT = "user-chat"
    AOI_MESSAGE_REGISTER = "aoi-message-register"
    AOI_MESSAGE_CANCEL = "aoi-message-cancel"


class Message(BaseModel):
    from_id: Optional[int] = None
    """sender id"""
    to_id: Optional[int] = None
    """target agent id or aoi id"""
    day: int
    """day"""
    t: float
    """tick"""
    kind: MessageKind
    """message kind"""
    payload: dict
    """message payload"""
    created_at: datetime = Field(default_factory=datetime.now)
    """message created at"""
    extra: Optional[dict] = None
    """extra information"""

    def __hash__(self):
        return hash((self.from_id, self.to_id, self.day, self.t, self.kind, self.created_at))


class Messager:
    """
    A class to manage message sending and receiving.

    - **Attributes**:
        - `_message_interceptor` (Optional[ray.ObjectRef]): Reference to a remote message interceptor object.
        - `_pending_messages` (list): List to store pending messages.
        - `_received_messages` (list): List to store received messages.
        - `_lock` (asyncio.Lock): Lock for thread-safe operations.
    """

    def __init__(
        self,
        exp_id: str,
    ):
        """
        Initialize the Messager.

        - **Args**:
            - `exp_id` (str): Experiment ID.
            - `message_interceptor` (Optional[ray.ObjectRef], optional): Reference to a message interceptor object.
        """
        self.exp_id = exp_id
        self._pending_messages: list[Message] = []
        self._received_messages: list[Message] = []
        self._lock = asyncio.Lock()
        get_logger().info("Messager initialized")

    @property
    def message_interceptor(self) -> Optional[ray.ObjectRef]:
        """
        Access the message interceptor reference.

        - **Returns**:
            - `Optional[ray.ObjectRef]`: The message interceptor reference.
        """
        return self._message_interceptor

    def set_message_interceptor(self, message_interceptor: ray.ObjectRef):
        """
        Set the message interceptor reference.

        - **Args**:
            - `message_interceptor` (ray.ObjectRef): The message interceptor reference to be set.
        """
        self._message_interceptor = message_interceptor

    @lock_decorator
    async def send_message(self, message: Message):
        """
        Send a message.

        - **Args**:
            - `message` (Message): Message to send.
        """
        self._pending_messages.append(message)

    @lock_decorator
    async def fetch_pending_messages(self):
        """
        Fetch messages from the pending messages list. (Called by AgentSimuation)
        """
        msgs = self._pending_messages
        self._pending_messages = []
        return msgs

    async def set_received_messages(self, messages: list[Message]):
        """
        Set the received messages. (Called by AgentSimuation)
        """
        self._received_messages = messages

    async def fetch_received_messages(self):
        """
        Fetch messages from the received messages list. (Called by AgentSociety)
        """
        msgs = self._received_messages
        self._received_messages = []
        return msgs

    # utility

    def get_subtopic_channel(self, agent_id: int, subtopic: str):
        return f"exps:{self.exp_id}:agents:{agent_id}:{subtopic}"

    def get_aoi_channel(self, aoi_id: int):
        return f"exps:{self.exp_id}:aois:{aoi_id}"

    def get_user_survey_channel(self, agent_id: int):
        return self.get_subtopic_channel(agent_id, "user-survey")

    def get_user_chat_channel(self, agent_id: int):
        return self.get_subtopic_channel(agent_id, "user-chat")

    def get_agent_chat_channel(self, agent_id: int):
        return self.get_subtopic_channel(agent_id, "agent-chat")

    def get_user_payback_channel(self):
        return f"exps:{self.exp_id}:user-payback"
