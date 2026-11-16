"""
Message chain building functionality for specialist system.

Handles construction of message chains for Bedrock invocation with examples and target images.

Few-shot examples are framed by a conversation script, a file the manifest names. The script is
a dialogue that tells the model the example images are reference only, then that the next image
is the only one to analyze, so the model does not mistake an example for the page it must read.
Its format is a sequence of ``<step>`` elements, each with a ``<user>`` and optionally an
``<assistant>`` turn::

    <step><user>The following images are EXAMPLES. Do not analyze these.</user>
          <assistant>Understood.</assistant></step>
    <step><user><example_images><example_image>[placeholder]</example_image></example_images></user>
          <assistant>Received.</assistant></step>
    <step><user><image_to_analyze>[placeholder]</image_to_analyze></user></step>

Exactly one ``<example_images>`` and one ``<image_to_analyze>`` must appear. The placeholders are
replaced by the real images: one image block for each example actually loaded, and the target
page. A trailing assistant turn is dropped so the request ends on a user turn.
"""

import logging
from typing import Dict, Any, List, Optional

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException


class MessageChainError(Exception):
    """Raised when message chain building fails."""

    pass


_EXAMPLES = "examples"
_TARGET = "target"
_TEXT = "text"


def _normalized_text(element) -> str:
    return " ".join("".join(element.itertext()).split())


def parse_conversation_script(script_xml: str) -> List[Dict[str, str]]:
    """Parse a conversation script into ordered turns.

    Each turn is ``{"role": "user"|"assistant", "kind": "text"|"examples"|"target", "text": ...}``.
    Raises ``MessageChainError`` for a script that is not well formed, has no steps, a step
    without a user turn, an empty turn, or does not contain exactly one example block and one
    target block. Used at runtime and by the staging check, so a bad script is caught before
    anything is deployed.
    """
    try:
        root = ElementTree.fromstring(script_xml)
    except (ElementTree.ParseError, DefusedXmlException) as error:
        raise MessageChainError(f"Conversation script is not valid XML: {error}") from error

    steps = root.findall("step")
    if not steps:
        raise MessageChainError("Conversation script has no <step> elements")

    turns: List[Dict[str, str]] = []
    examples_blocks = 0
    target_blocks = 0
    for number, step in enumerate(steps, start=1):
        user = step.find("user")
        if user is None:
            raise MessageChainError(f"Conversation script step {number} has no <user> turn")
        if user.find("example_images") is not None:
            examples_blocks += 1
            turns.append({"role": "user", "kind": _EXAMPLES, "text": ""})
        elif user.find("image_to_analyze") is not None:
            target_blocks += 1
            turns.append({"role": "user", "kind": _TARGET, "text": ""})
        else:
            text = _normalized_text(user)
            if not text:
                raise MessageChainError(f"Conversation script step {number} has an empty user turn")
            turns.append({"role": "user", "kind": _TEXT, "text": text})
        assistant = step.find("assistant")
        if assistant is not None:
            text = _normalized_text(assistant)
            if not text:
                raise MessageChainError(
                    f"Conversation script step {number} has an empty assistant turn"
                )
            turns.append({"role": "assistant", "kind": _TEXT, "text": text})

    if examples_blocks != 1 or target_blocks != 1:
        raise MessageChainError(
            "Conversation script needs exactly one <example_images> and one <image_to_analyze>; "
            f"found {examples_blocks} and {target_blocks}"
        )
    return turns


def _image_block(base64_data: str) -> Dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_data},
    }


class MessageChainBuilder:
    """Constructs message chains for Bedrock invocation."""

    def __init__(self):
        """Initialize the message chain builder."""
        self.logger = logging.getLogger(__name__)

    def create_message_chain(
        self,
        target_image: str,
        examples: List[str],
        analysis_text: str,
        conversation_script: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Create a complete message chain for Bedrock invocation.

        Args:
            target_image: Base64 encoded target image
            examples: Base64 encoded example images, already limited by the caller
            analysis_text: Text describing what type of analysis to perform
            conversation_script: The manifest's conversation script, required with examples

        Returns:
            List of message dictionaries for Bedrock

        Raises:
            MessageChainError: If message chain creation fails
        """
        try:
            if examples:
                if not conversation_script:
                    raise MessageChainError(
                        "Examples were loaded without a conversation script to frame them"
                    )
                messages = self.create_conversation_chain(
                    conversation_script, examples, target_image, analysis_text
                )
                self.logger.info(
                    "Created message chain with %d examples and %d messages",
                    len(examples),
                    len(messages),
                )
                return messages

            messages: List[Dict[str, Any]] = []
            self.logger.info("No examples provided for message chain")
            self.add_target_image(messages, target_image, analysis_text)
            self.logger.info("Created message chain with %d messages", len(messages))
            return messages

        except MessageChainError:
            raise
        except Exception as e:
            raise MessageChainError(f"Failed to create message chain: {e}") from e

    def create_conversation_chain(
        self,
        script_xml: str,
        examples: List[str],
        target_image: str,
        analysis_text: str,
    ) -> List[Dict[str, Any]]:
        """Build the chain the conversation script describes, with the real images in place."""
        if not target_image or not target_image.strip():
            raise MessageChainError("Target image cannot be empty")
        if any(not example or not example.strip() for example in examples):
            raise MessageChainError("Example images cannot be empty")

        messages: List[Dict[str, Any]] = []
        for turn in parse_conversation_script(script_xml):
            if turn["role"] == "assistant":
                content: List[Dict[str, Any]] = [{"type": "text", "text": turn["text"]}]
            elif turn["kind"] == _EXAMPLES:
                content = [_image_block(example) for example in examples]
            elif turn["kind"] == _TARGET:
                content = [
                    _image_block(target_image),
                    {
                        "type": "text",
                        "text": (
                            f"Please analyze the {analysis_text} in this image and provide "
                            "a detailed transcription."
                        ),
                    },
                ]
            else:
                content = [{"type": "text", "text": turn["text"]}]
            messages.append({"role": turn["role"], "content": content})

        # The request must end on a user turn: a trailing assistant turn would be a prefill,
        # which newer models reject.
        while messages and messages[-1]["role"] == "assistant":
            messages.pop()
        self.validate_message_chain(messages)
        return messages

    def add_target_image(
        self, messages: List[Dict[str, Any]], image: str, analysis_text: str
    ) -> None:
        """
        Add the target image for analysis to the message chain.

        Args:
            messages: Message list to append to
            image: Base64 encoded target image
            analysis_text: Text describing the analysis type

        Raises:
            MessageChainError: If adding target image fails
        """
        try:
            if not image or not image.strip():
                raise MessageChainError("Target image cannot be empty")

            target_message = {
                "role": "user",
                "content": [
                    _image_block(image),
                    {
                        "type": "text",
                        "text": f"Please analyze the {analysis_text} in this image and provide a detailed transcription.",
                    },
                ],
            }

            messages.append(target_message)
            self.logger.debug("Added target image to message chain")

        except Exception as e:
            raise MessageChainError(f"Failed to add target image to chain: {e}") from e

    def validate_message_chain(self, messages: List[Dict[str, Any]]) -> bool:
        """
        Validate that a message chain is properly formatted.

        Args:
            messages: List of message dictionaries to validate

        Returns:
            True if message chain is valid

        Raises:
            MessageChainError: If message chain is invalid
        """
        if not messages:
            raise MessageChainError("Message chain cannot be empty")

        if not isinstance(messages, list):
            raise MessageChainError("Messages must be a list")

        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise MessageChainError(f"Message {i} must be a dictionary")

            if "role" not in message:
                raise MessageChainError(f"Message {i} missing 'role' field")

            if "content" not in message:
                raise MessageChainError(f"Message {i} missing 'content' field")

            if message["role"] not in ["user", "assistant"]:
                raise MessageChainError(
                    f"Message {i} has invalid role: {message['role']}"
                )

            if not isinstance(message["content"], list):
                raise MessageChainError(f"Message {i} content must be a list")

            # Validate content structure
            for j, content_item in enumerate(message["content"]):
                if not isinstance(content_item, dict):
                    raise MessageChainError(
                        f"Message {i} content item {j} must be a dictionary"
                    )

                if "type" not in content_item:
                    raise MessageChainError(
                        f"Message {i} content item {j} missing 'type' field"
                    )

                if content_item["type"] not in ["text", "image"]:
                    raise MessageChainError(
                        f"Message {i} content item {j} has invalid type: {content_item['type']}"
                    )

        if messages[-1]["role"] != "user":
            raise MessageChainError("Message chain must end with a user message")

        return True
