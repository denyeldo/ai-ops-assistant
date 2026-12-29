from collections.abc import Sequence

from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_ollama import ChatOllama

from app.config.settings import Settings


class LLMClient:

    def __init__(
        self,
        settings: Settings,
    ):

        self.settings = settings

        self.chat_model = ChatOllama(
            model=settings.llm_model,

            base_url=str(
                settings.llm_base_url
            ).rstrip("/"),

            temperature=settings.llm_temperature,

            num_predict=settings.llm_num_predict,

            client_kwargs={
                "timeout": settings.llm_timeout,
            },
        )

    # -------------------------------------------------
    # Synchronous model invocation
    # -------------------------------------------------

    def invoke(
        self,
        messages: Sequence[BaseMessage],
    ) -> AIMessage:

        response = self.chat_model.invoke(
            list(messages)
        )

        if not isinstance(
            response,
            AIMessage,
        ):

            raise ValueError(
                "Unexpected model response type"
            )

        return response

    # -------------------------------------------------
    # Asynchronous model invocation
    # -------------------------------------------------

    async def ainvoke(
        self,
        messages: Sequence[BaseMessage],
    ) -> AIMessage:

        response = await self.chat_model.ainvoke(
            list(messages)
        )

        if not isinstance(
            response,
            AIMessage,
        ):

            raise ValueError(
                "Unexpected model response type"
            )

        return response

    # -------------------------------------------------
    # Convenience method for basic chat
    # -------------------------------------------------

    async def chat(
        self,
        system_prompt: str,
        message: str,
    ) -> AIMessage:

        messages = [
            SystemMessage(
                content=system_prompt,
            ),

            HumanMessage(
                content=message,
            ),
        ]

        return await self.ainvoke(
            messages
        )