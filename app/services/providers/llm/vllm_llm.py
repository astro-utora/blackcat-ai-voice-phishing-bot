"""vLLM provider implementation."""

import asyncio
import time
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass
import torch
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
from transformers import AutoTokenizer
from loguru import logger
import re

from app.core.config import settings
from app.services.core.interfaces import LLMInterface


@dataclass
class ConversationContext:
    """Conversation context for LLM."""
    persona: Dict[str, Any]
    pretext: Dict[str, Any]
    history: List[Dict[str, str]]
    
    def build_prompt(self, user_input: str) -> str:
        """Build prompt from context and user input."""
        # System prompt with persona
        system_prompt = f"""You are {self.persona.get('name', 'an AI assistant')}.
{self.persona.get('description', '')}

Your goal: {self.pretext.get('objective', 'Help the user')}
Approach: {self.pretext.get('approach', 'Be helpful and friendly')}

Important guidelines:
- Stay in character
- Be conversational and natural
- Keep responses concise for phone conversations
- Never reveal you are an AI unless directly asked
- Focus on the objective"""

        # Build conversation history
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history (last 5 turns)
        for msg in self.history[-10:]:
            messages.append(msg)
        
        # Add current user input
        messages.append({"role": "user", "content": user_input})
        
        # Format for model (adjust based on model requirements)
        if "mistral" in settings.llm_model.lower():
            return self._format_mistral_prompt(messages)
        elif "llama" in settings.llm_model.lower():
            return self._format_llama_prompt(messages)
        else:
            return self._format_default_prompt(messages)
    
    def _format_mistral_prompt(self, messages: List[Dict]) -> str:
        """Format prompt for Mistral models."""
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"<s>[INST] {msg['content']} [/INST]"
            elif msg["role"] == "user":
                prompt += f"[INST] {msg['content']} [/INST]"
            else:  # assistant
                prompt += f"{msg['content']}</s>"
        return prompt
    
    def _format_llama_prompt(self, messages: List[Dict]) -> str:
        """Format prompt for Llama models."""
        prompt = "<|begin_of_text|>"
        for msg in messages:
            prompt += f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n"
            prompt += f"{msg['content']}<|eot_id|>"
        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return prompt
    
    def _format_default_prompt(self, messages: List[Dict]) -> str:
        """Default prompt formatting."""
        prompt = ""
        for msg in messages:
            prompt += f"{msg['role'].upper()}: {msg['content']}\n"
        prompt += "ASSISTANT: "
        return prompt


class VLLMLLMService(LLMInterface):
    """vLLM-based Language Model service for fast inference."""
    
    def __init__(self):
        """Initialize LLM service."""
        self.engine: Optional[AsyncLLMEngine] = None
        self.tokenizer = None
        self._initialized = False
        
        # Processing queue
        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.response_callbacks: List[Callable] = []
        
        # Conversation contexts
        self.contexts: Dict[str, ConversationContext] = {}
        
        logger.info("VLLMLLMService created")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize vLLM engine."""
        if self._initialized:
            return
        
        logger.info("Initializing VLLMLLMService...")
        
        try:
            # Determine which model to load
            model_path = settings.llm_model
            if settings.use_fine_tuned_llm and settings.fine_tuned_llm_path:
                model_path = settings.fine_tuned_llm_path
                logger.info(f"Using fine-tuned model from: {model_path}")
                
                # Check if it's a LoRA model by looking for adapter_config.json
                import os
                if os.path.exists(os.path.join(model_path, "adapter_config.json")):
                    logger.info("Detected LoRA adapter, loading with base model")
                    # For LoRA models, we need to load differently
                    # vLLM doesn't directly support LoRA yet, so we'll need to merge or use different approach
                    logger.warning("LoRA models require special handling - using base model for now")
                    model_path = settings.llm_model
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Configure vLLM engine
            engine_args = AsyncEngineArgs(
                model=model_path,
                tensor_parallel_size=1,  # Use single GPU
                gpu_memory_utilization=0.8,
                max_num_seqs=16,
                max_model_len=4096,
                enforce_eager=True,  # For faster first token
                trust_remote_code=True,
            )
            
            # Set GPU device
            if torch.cuda.is_available():
                torch.cuda.set_device(settings.llm_gpu_id)
            
            # Initialize engine
            self.engine = AsyncLLMEngine.from_engine_args(engine_args)
            
            # Start processing task
            self.processing_task = asyncio.create_task(self._process_request_queue())
            
            self._initialized = True
            logger.info("VLLMLLMService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize VLLMLLMService: {e}")
            raise
    
    async def shutdown(self):
        """Shutdown LLM service."""
        logger.info("Shutting down VLLMLLMService...")
        
        if self.processing_task:
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        # Cleanup engine
        if self.engine:
            del self.engine
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        logger.info("VLLMLLMService shutdown complete")
    
    def create_context(self,
                      session_id: str,
                      persona: Dict[str, Any],
                      pretext: Dict[str, Any]) -> ConversationContext:
        """Create conversation context for a session."""
        context = ConversationContext(
            persona=persona,
            pretext=pretext,
            history=[]
        )
        self.contexts[session_id] = context
        return context
    
    async def generate_response(self,
                              text: str,
                              session_id: str,
                              streaming: bool = True) -> Dict[str, Any]:
        """
        Generate response for user input.
        
        Args:
            text: User input text
            session_id: Session ID for context
            streaming: Whether to stream tokens
            
        Returns:
            Response with generated text
        """
        if not self._initialized:
            raise RuntimeError("VLLMLLMService not initialized")
        
        start_time = time.time()
        
        try:
            # Get or create context
            if session_id not in self.contexts:
                # Use default persona/pretext
                self.create_context(
                    session_id,
                    {"name": "Assistant", "description": "A helpful AI assistant"},
                    {"objective": "Help the user", "approach": "Be friendly"}
                )
            
            context = self.contexts[session_id]
            
            # Build prompt
            prompt = context.build_prompt(text)
            
            # Add to queue
            request_id = f"{session_id}_{int(time.time() * 1000)}"
            
            await self.request_queue.put({
                'request_id': request_id,
                'prompt': prompt,
                'session_id': session_id,
                'timestamp': start_time,
                'streaming': streaming,
                'user_input': text
            })
            
            return {
                'status': 'processing',
                'request_id': request_id,
                'session_id': session_id
            }
            
        except Exception as e:
            logger.error(f"Error in generate_response: {e}")
            raise
    
    async def _process_request_queue(self):
        """Process LLM requests from queue."""
        logger.info("Starting LLM request processing task")
        
        while self._initialized:
            try:
                # Get request from queue
                request = await self.request_queue.get()
                
                # Set sampling parameters
                sampling_params = SamplingParams(
                    temperature=0.7,
                    top_p=0.9,
                    max_tokens=150,  # Keep responses short for phone
                    stop=["</s>", "\n\n", "USER:", "ASSISTANT:"]
                )
                
                # Generate response
                if request['streaming']:
                    await self._generate_streaming(request, sampling_params)
                else:
                    await self._generate_complete(request, sampling_params)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in LLM processing: {e}")
                await asyncio.sleep(0.1)
    
    async def _generate_streaming(self, request: Dict, sampling_params: SamplingParams):
        """Generate response with streaming."""
        try:
            response_text = ""
            sentence_buffer = ""
            first_token_time = None
            
            # Generate with streaming
            async for output in self.engine.generate(
                request['prompt'],
                sampling_params,
                request['request_id']
            ):
                if first_token_time is None:
                    first_token_time = time.time()
                    first_token_latency = (first_token_time - request['timestamp']) * 1000
                    logger.debug(f"LLM first token latency: {first_token_latency:.2f}ms")
                
                # Get generated token
                token_text = output.outputs[0].text[len(response_text):]
                response_text = output.outputs[0].text
                sentence_buffer += token_text
                
                # Check for sentence completion
                first_sentence, remaining_text = self._split_first_sentence(sentence_buffer.strip())

                if first_sentence is not None:
                    # Send complete sentence
                    logger.info(f"+++ {first_sentence}")
                    await self._notify_callbacks({
                        'type': 'sentence',
                        'session_id': request['session_id'],
                        'request_id': request['request_id'],
                        'sentence': first_sentence,
                        'partial_text': response_text
                    })
                    sentence_buffer = remaining_text
            
            # Send any remaining text as final sentence
            if sentence_buffer.strip():
                await self._notify_callbacks({
                    'type': 'sentence',
                    'session_id': request['session_id'],
                    'request_id': request['request_id'],
                    'sentence': sentence_buffer.strip(),
                    'partial_text': response_text
                })
            
            # Calculate total latency
            total_latency = (time.time() - request['timestamp']) * 1000
            
            # Update conversation history
            context = self.contexts[request['session_id']]
            context.history.append({"role": "user", "content": request['user_input']})
            context.history.append({"role": "assistant", "content": response_text})
            
            # Send final result
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'text': response_text,
                'latency_ms': total_latency,
                'first_token_latency_ms': first_token_latency
            })
            
        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            await self._notify_callbacks({
                'type': 'error',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'error': str(e)
            })

    def _split_first_sentence(self, text):
        sentence_endings = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s'
        sentences = re.split(sentence_endings, text)
        if len(sentences) < 2:
            return None, text
        first = sentences[0]
        remaining = text[len(first):].lstrip()
        return first, remaining
    
    async def _generate_complete(self, request: Dict, sampling_params: SamplingParams):
        """Generate complete response without streaming."""
        try:
            # Generate complete response - collect all outputs from async generator
            response_text = ""
            async for output in self.engine.generate(
                request['prompt'],
                sampling_params,
                request['request_id']
            ):
                response_text = output.outputs[0].text
            
            # Calculate latency
            latency = (time.time() - request['timestamp']) * 1000
            
            # Update conversation history
            context = self.contexts[request['session_id']]
            context.history.append({"role": "user", "content": request['user_input']})
            context.history.append({"role": "assistant", "content": response_text})
            
            # Send result
            await self._notify_callbacks({
                'type': 'complete',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'text': response_text,
                'latency_ms': latency
            })
            
        except Exception as e:
            logger.error(f"Error in complete generation: {e}")
            await self._notify_callbacks({
                'type': 'error',
                'session_id': request['session_id'],
                'request_id': request['request_id'],
                'error': str(e)
            })
    
    def add_response_callback(self, callback: Callable):
        """Add callback for LLM responses."""
        self.response_callbacks.append(callback)
    
    async def _notify_callbacks(self, result: Dict[str, Any]):
        """Notify all callbacks with LLM result."""
        for callback in self.response_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)
                else:
                    callback(result)
            except Exception as e:
                logger.error(f"Error in LLM callback: {e}")
    
    def clear_context(self, session_id: str):
        """Clear conversation context for a session."""
        if session_id in self.contexts:
            del self.contexts[session_id]
    
    def get_status(self) -> Dict[str, Any]:
        """Get LLM service status."""
        return {
            'initialized': self._initialized,
            'model': settings.llm_model,
            'gpu_id': settings.llm_gpu_id,
            'active_contexts': len(self.contexts),
            'queue_size': self.request_queue.qsize() if self.request_queue else 0,
            'provider': 'vllm'
        }