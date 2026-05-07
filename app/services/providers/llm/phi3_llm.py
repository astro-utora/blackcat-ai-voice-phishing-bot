"""Phi-3 3B LLM provider implementation."""

import asyncio
import time
import os
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread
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
        """Build prompt from context and user input for Phi-3."""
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

        # Build messages for Phi-3 format
        messages = []
        
        # Add system message
        messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history (last 5 turns)
        for msg in self.history[-10:]:
            messages.append(msg)
        
        # Add current user input
        messages.append({"role": "user", "content": user_input})
        
        # Format for Phi-3
        return self._format_phi3_prompt(messages)
    
    def _format_phi3_prompt(self, messages: List[Dict]) -> str:
        """Format prompt for Phi-3 models."""
        # Phi-3 uses a specific chat template
        formatted_messages = []
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                formatted_messages.append(f"<|system|>\n{content}<|end|>")
            elif role == "user":
                formatted_messages.append(f"<|user|>\n{content}<|end|>")
            elif role == "assistant":
                formatted_messages.append(f"<|assistant|>\n{content}<|end|>")
        
        # Join all messages and add the assistant prompt
        prompt = "\n".join(formatted_messages) + "\n<|assistant|>\n"
        return prompt


class Phi3LLMService(LLMInterface):
    """Phi-3 3B model for fast local inference."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize LLM service."""
        self.model_path = model_path or os.path.join(settings.models_dir, "phi-3-mini-4k-instruct")
        self.model = None
        self.tokenizer = None
        self.device = None
        self._initialized = False
        
        # Processing queue
        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.processing_task: Optional[asyncio.Task] = None
        
        # Callbacks
        self.response_callbacks: List[Callable] = []
        
        # Conversation contexts
        self.contexts: Dict[str, ConversationContext] = {}
        
        # Model configuration
        self.max_new_tokens = 150  # Keep responses short for phone
        self.temperature = 0.7
        self.top_p = 0.9
        self.do_sample = True
        
        logger.info("Phi3LLMService created")
    
    @property
    def is_initialized(self) -> bool:
        """Check if service is initialized."""
        return self._initialized
    
    async def initialize(self):
        """Initialize Phi-3 model."""
        if self._initialized:
            return
        
        logger.info("Initializing Phi3LLMService...")
        
        try:
            # Set device
            if torch.cuda.is_available():
                self.device = f"cuda:{settings.llm_gpu_id}"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
            
            logger.info(f"Loading Phi-3 model from {self.model_path} on {self.device}")
            
            # Load model and tokenizer in thread pool
            loop = asyncio.get_event_loop()
            self.tokenizer, self.model = await loop.run_in_executor(
                None,
                self._load_model
            )
            
            # Start processing task
            self.processing_task = asyncio.create_task(self._process_request_queue())
            
            self._initialized = True
            logger.info("Phi3LLMService initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Phi3LLMService: {e}")
            raise
    
    def _load_model(self):
        """Load Phi-3 model and tokenizer (sync function for thread pool)."""
        # Check if model exists locally
        if not os.path.exists(self.model_path):
            logger.info(f"Model not found at {self.model_path}, downloading from HuggingFace...")
            model_id = "microsoft/Phi-3-mini-4k-instruct"
        else:
            logger.info(f"Loading model from local path: {self.model_path}")
            model_id = self.model_path
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=settings.models_dir if not os.path.exists(self.model_path) else None
        )
        
        # Add padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with appropriate settings
        model_kwargs = {
            "trust_remote_code": True,
            "cache_dir": settings.models_dir if not os.path.exists(self.model_path) else None,
            "torch_dtype": torch.float16 if self.device != "cpu" else torch.float32,
            "low_cpu_mem_usage": True,
            "attn_implementation": "eager",  # Use eager attention to avoid flash-attention issues
        }
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            **model_kwargs
        )
        
        # Move model to device
        model = model.to(self.device)
        
        # Set to evaluation mode
        model.eval()
        
        # Log model info
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Loaded Phi-3 model with {total_params / 1e9:.2f}B parameters")
        
        return tokenizer, model
    
    async def shutdown(self):
        """Shutdown LLM service."""
        logger.info("Shutting down Phi3LLMService...")
        
        if self.processing_task:
            self.processing_task.cancel()
            try:
                await self.processing_task
            except asyncio.CancelledError:
                pass
        
        # Clear model from memory
        if self.model:
            del self.model
        if self.tokenizer:
            del self.tokenizer
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        logger.info("Phi3LLMService shutdown complete")
    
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
            raise RuntimeError("Phi3LLMService not initialized")
        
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
                
                # Generate response
                if request['streaming']:
                    await self._generate_streaming(request)
                else:
                    await self._generate_complete(request)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in LLM processing: {e}")
                await asyncio.sleep(0.1)
    
    async def _generate_streaming(self, request: Dict):
        """Generate response with streaming."""
        try:
            response_text = ""
            sentence_buffer = ""
            first_token_time = None
            
            # Tokenize input
            inputs = self.tokenizer(
                request['prompt'],
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            # Create streamer
            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True
            )
            
            # Generation kwargs
            generation_kwargs = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "do_sample": self.do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": False  # Disable cache to avoid compatibility issues
            }
            
            # Start generation in thread
            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # Stream tokens
            for token_text in streamer:
                if first_token_time is None:
                    first_token_time = time.time()
                    first_token_latency = (first_token_time - request['timestamp']) * 1000
                    logger.debug(f"LLM first token latency: {first_token_latency:.2f}ms")
                
                response_text += token_text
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
            
            # Wait for generation to complete
            thread.join()
            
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
                'first_token_latency_ms': first_token_latency if first_token_time else 0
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
        """Split text to get first complete sentence."""
        sentence_endings = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s'
        sentences = re.split(sentence_endings, text)
        if len(sentences) < 2:
            return None, text
        first = sentences[0]
        remaining = text[len(first):].lstrip()
        return first, remaining
    
    async def _generate_complete(self, request: Dict):
        """Generate complete response without streaming."""
        try:
            # Tokenize input
            inputs = self.tokenizer(
                request['prompt'],
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                try:
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        do_sample=self.do_sample,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True
                    )
                except AttributeError as e:
                    if "seen_tokens" in str(e):
                        # Fallback for cache compatibility issues
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=self.max_new_tokens,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            do_sample=self.do_sample,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                            use_cache=False
                        )
                    else:
                        raise
            
            # Decode response
            response_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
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
            'model': 'microsoft/Phi-3-mini-4k-instruct',
            'model_path': self.model_path,
            'device': self.device,
            'active_contexts': len(self.contexts),
            'queue_size': self.request_queue.qsize() if self.request_queue else 0,
            'provider': 'phi3'
        }