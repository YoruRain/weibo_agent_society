"""
NOTE 同样需要考虑修改的问题，微博社区是否需要这个组件？


消息拦截器模块，用于处理和验证Agent之间的消息传递。
该模块主要包含MessageInterceptor类，用于拦截和处理基于配置规则的消息。
主要功能:
1. 消息验证和转发
2. 与大语言模型(LLM)集成
3. 监督者(supervisor)管理
4. 消息有效性检查
类:
    MessageInterceptor: 消息拦截和处理的主要类
属性:
    - _llm: 大语言模型实例
    - validation_dict: 存储消息验证结果的字典
    - _supervisor: 监督者实例
主要方法:
    - forward(): 转发和处理消息
    - set_supervisor(): 设置监督者
    - supervisor: 监督者属性访问器
    - llm: LLM实例属性访问器
消息处理流程:
1. 接收消息列表
2. 通过监督者验证消息
3. 处理无效消息
4. 生成反馈消息
5. 返回处理后的消息列表

"""

from ..llm import LLM, LLMConfig
from .messager import Message, MessageKind


__all__ = [
    "MessageInterceptor",
]


class MessageInterceptor:
    """
    A class to intercept and process messages based on configured rules.
    """

    def __init__(
        self,
        llm_config: list[LLMConfig],
    ) -> None:
        """
        Initialize the MessageInterceptor with optional configuration.

        - **Args**:
            - `llm_config` (LLMConfig): Configuration dictionary for initializing the LLM instance. Defaults to None.
        """
        self._llm = LLM(llm_config)
        # round related
        self.validation_dict: dict[Message, bool] = {}
        self._supervisor = None

    async def set_supervisor(self, supervisor):
        self._supervisor = supervisor

    # Property accessors
    @property
    def supervisor(self):
        if self._supervisor is None:
            raise RuntimeError("Supervisor not set")
        return self._supervisor

    @property
    def llm(self) -> LLM:
        """
        Access the Large Language Model instance.

        - **Description**:
            - Provides access to the internal LLM instance. Raises an error if accessed before assignment.

        - **Raises**:
            - `RuntimeError`: If accessed before setting the LLM.

        - **Returns**:
            - `LLM`: The Large Language Model instance.
        """
        if self._llm is None:
            raise RuntimeError("LLM access before assignment, please `set_llm` first!")
        return self._llm

    # Message forwarding related methods
    async def forward(self, messages: list[Message]) -> list[Message]:
        # reset round related variables
        new_round_validation_dict, persuasion_messages = await self.supervisor.forward(
            messages
        )
        result_messages: list[Message] = []
        for msg in messages:
            if msg.kind == MessageKind.AGENT_CHAT:
                is_valid = new_round_validation_dict.get(msg, True)
                if is_valid:
                    result_messages.append(msg)
                else:
                    # add message to from_id
                    result_messages.append(
                        Message(
                            from_id=msg.to_id,
                            to_id=msg.from_id,
                            kind=MessageKind.AGENT_CHAT,
                            payload={"content": "Message sent failed"},
                            day=msg.day,
                            t=msg.t,
                        )
                    )
            else:
                result_messages.append(msg)
        result_messages.extend(persuasion_messages)
        return result_messages
