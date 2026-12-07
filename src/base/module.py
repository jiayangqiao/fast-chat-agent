import warnings
from langchain.chains.base import Chain
from langchain_core.pydantic_v1 import Field
from typing import List, Any, Generator
from abc import ABC, abstractmethod
from src.base.chain import LLMChainModule
from src.base.utils import split_string_at_last_caret


class LLMModule(Chain):
    """
    Responsible for injecting a large language model (LLM) instance into an LLMChainModule,
    creating an inference module that combines the prompt with the large model.
    """

    chain: LLMChainModule = Field(...)

    @classmethod
    def from_llm(cls, llm, prompt, verbose: bool = False, **kwargs) -> "LLMModule":
        """
        This method is responsible for connecting a built large language model with an LLMChainModule,
        creating an executable large language model inference module.

        Args:
            llm: The large language model instance.
            prompt: The original prompt (containing abstract placeholders).
            verbose: Execution mode.
            **kwargs: All other parameters.

        Returns:
            LLMModule: An executable large language model inference module.
        """
        chain = LLMChainModule.from_llm(llm=llm, prompt=prompt, verbose=verbose)
        return cls(chain=chain, verbose=verbose, **kwargs)

    @property
    def input_keys(self) -> List:
        """
        Retrieves the names of the placeholders in the current large model inference module's prompt.

        Returns:
            List[str]: The names of the placeholders in the prompt.
        """
        return self.chain.get_input_variables()

    @property
    def output_keys(self) -> List:
        """
        Retrieves the keywords output by the current large model inference module.

        Returns:
            List[str]: The output keywords.
        """
        return []

    @property
    def _chain_type(self) -> str:
        """
        Retrieves the type of the current inference module.

        Returns:
            str: The type of the inference module.
        """
        return getattr(self.chain,'chain_type','unknown')

    def _call(self, *args, **kwargs) -> Any:
        """
        This method is deprecated and is now defined by abstract subclasses to execute inference.

        Args:
            *args: Arguments.
            **kwargs: Keyword arguments.

        Returns:
            Any: The inference result.

        Note:
            This method is deprecated. Please refer to subclass implementations for executing inference.
        """
        warnings.warn("This method is deprecated. Please refer to subclass implementations.")
    
    async def async_stream(self, *args, **kwargs) -> Generator:
        """Executes an asynchronous streaming inference call.

        Composes the final prompt from provided arguments and keyword arguments,
        then initiates a streaming inference session with the underlying LLM.

        Args:
            *args: Positional arguments passed to the method (currently unused).
            **kwargs: Keyword arguments used to compose the prompt and configure
                the inference request. Expected keys depend on the implementation
                of `get_composed_prompt`.

        Returns:
            Generator: An asynchronous generator yielding streaming response chunks
                from the LLM inference result.

        Raises:
            Exception: Propagates any errors encountered during prompt composition
                or the underlying LLM inference process.
        """
        # Asynchronously construct the full prompt based on input kwargs
        prompt = await self.chain.get_composed_prompt(include_request_id=True, **kwargs)
        user_prompt, request_id = split_string_at_last_caret(prompt)
        # Initialize the streaming inference generator from the LLM instance
        llm_instance = self.chain.llm
        generator = llm_instance.stream_inference(request_id, user_prompt)
        return generator
