"""Call manager service for managing a single call session."""

import asyncio
from typing import Dict, Optional, List, Any, Callable
from datetime import datetime
import uuid
from loguru import logger

from app.models.call_session import CallSession, CallState
from app.services.telephony.sip_connector import SIPConnector
from app.services.core.interfaces import STTInterface, LLMInterface, TTSInterface
from app.services.core.service_factory import ServiceFactory
from app.services.core.vad_service import VADService
from app.core.config import settings


class CallManager:
    """Manages a single call session and coordinates services."""
    
    def __init__(self):
        """Initialize call manager."""
        self.current_session: Optional[CallSession] = None
        self.sip_connector: Optional[SIPConnector] = None
        self.stt_service: Optional[STTInterface] = None
        self.llm_service: Optional[LLMInterface] = None
        self.tts_service: Optional[TTSInterface] = None
        self.vad_service: Optional[VADService] = None
        self._initialized = False
        
    def add_call_callback(self, callback: Callable):
        """Add callback for call events."""
        if self.sip_connector:
            self.sip_connector.add_call_callback(callback)

    async def initialize(self):
        """Initialize all services."""
        if self._initialized:
            return
        
        logger.info("Initializing CallManager...")
        
        try:
            # Initialize services using factory
            self.sip_connector = SIPConnector()
            await self.sip_connector.connect()
            
            # Register call callback to handle call end events
            self.sip_connector.add_call_callback(self._handle_call_callback)
            
            # Create services using factory
            self.stt_service = ServiceFactory.create_stt_service()
            await self.stt_service.initialize()
            
            self.llm_service = ServiceFactory.create_llm_service()
            await self.llm_service.initialize()
            
            self.tts_service = ServiceFactory.create_tts_service()
            await self.tts_service.initialize()
            
            self.vad_service = VADService()
            await self.vad_service.initialize()
            
            self._initialized = True
            logger.info("CallManager initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize CallManager: {e}")
            raise

    async def _handle_call_callback(self, event: Dict[str, Any]):
        """Handle call events from SIP connector."""
        logger.debug(f"Call callback received: {event.get('type')} for call {event.get('call_id')}")
        
        # Handle call ended event to clear current session
        if event.get('type') == 'call_ended' and self.current_session:
            if event.get('call_id') == self.current_session.call_id:
                logger.info(f"Call {self.current_session.call_id} ended, clearing session")
                await self.current_session.stop()
                self.current_session = None

    async def shutdown(self):
        """Shutdown all services and active call."""
        logger.info("Shutting down CallManager...")
        
        # End active session if exists
        if self.current_session:
            await self.end_current_session()
        
        # Shutdown services
        if self.sip_connector:
            await self.sip_connector.disconnect()
        
        if self.stt_service:
            await self.stt_service.shutdown()
        
        if self.llm_service:
            await self.llm_service.shutdown()
        
        if self.tts_service:
            await self.tts_service.shutdown()
        
        self._initialized = False
        logger.info("CallManager shutdown complete")
    
    def has_active_call(self) -> bool:
        """Check if there's currently an active call."""
        return self.current_session is not None and self.current_session.state != CallState.ENDED
    
    async def create_outbound_call(
        self,
        phone_number: str,
        spoof_number: str,
        persona_id: str,
        pretext_id: str,
        dtmf_digits: str,
        lags: str
    ) -> str:
        """Create a new outbound call."""
        if not self._initialized:
            raise RuntimeError("CallManager not initialized")
        
        # Check if there's already an active call
        if self.has_active_call():
            raise RuntimeError(f"Cannot create new call - call {self.current_session.call_id} is already active")
        
        # Get data loader to access persona voice
        from app.core import state as app_state
        data_loader = app_state.get_data_loader()
        
        # Set voice for this persona if available
        if data_loader and self.tts_service:
            voice_file = data_loader.get_persona_voice(persona_id)
            if voice_file:
                self.tts_service.set_voice_for_persona(persona_id, voice_file)
                logger.info(f"Set voice for persona {persona_id}: {voice_file}")
        
        # Generate call ID
        call_id = str(uuid.uuid4())
        
        # Create session
        session = CallSession(
            call_id=call_id,
            phone_number=phone_number,
            persona_id=persona_id,
            pretext_id=pretext_id,
            stt_service=self.stt_service,
            llm_service=self.llm_service,
            tts_service=self.tts_service,
            vad_service=self.vad_service
        )
        
        # Set as current session
        self.current_session = session
        
        # Start session
        await session.start()
        
        # Register audio callback to connect SIP audio to session
        if self.sip_connector:
            self.sip_connector.add_audio_callback(self._handle_audio_callback)
            logger.info(f"Registered audio callback for call {call_id}")
        
        # Start outbound audio task
        asyncio.create_task(self._process_outbound_audio())
        
        # Initiate SIP call
        await self.sip_connector.place_call(
            call_id=call_id,
            phone_number=phone_number,
            spoof_number=spoof_number,
            dtmf_digits=dtmf_digits,
            lags=lags
        )
        
        logger.info(f"Created outbound call {call_id} to {phone_number}")
        return call_id
    
    async def get_or_create_session(self, call_id: str) -> CallSession:
        """Get existing session or create new one for inbound calls."""
        # If we already have a session with this call_id, return it
        if self.current_session and self.current_session.call_id == call_id:
            return self.current_session
        
        # Check if there's already an active call with different call_id
        if self.has_active_call():
            raise RuntimeError(f"Cannot create new session - call {self.current_session.call_id} is already active")
        
        # Create new session for inbound call
        session = CallSession(
            call_id=call_id,
            phone_number="unknown",
            persona_id="default",
            pretext_id="default",
            stt_service=self.stt_service,
            llm_service=self.llm_service,
            tts_service=self.tts_service,
            vad_service=self.vad_service
        )
        
        self.current_session = session
        await session.start()
        
        # Register audio callback for inbound calls too
        if self.sip_connector:
            self.sip_connector.add_audio_callback(self._handle_audio_callback)
        
        # Start outbound audio task for inbound calls
        asyncio.create_task(self._process_outbound_audio())
        
        return session
    
    async def end_current_session(self):
        """End the current active call session."""
        if not self.current_session:
            logger.warning("Attempted to end session when none exists")
            return
        
        call_id = self.current_session.call_id
        
        # Stop the session
        await self.current_session.stop()
        
        # End SIP call if active
        if self.sip_connector:
            await self.sip_connector.end_call(call_id)
        
        # Clear current session
        self.current_session = None
        
        logger.info(f"Ended session {call_id}")
    
    async def _handle_audio_callback(self, event: Dict[str, Any]):
        """Handle audio events from SIP connector."""
        logger.debug(f"Audio callback received: {event.get('type')} for call {event.get('call_id')}")
        
        if not self.current_session:
            logger.warning("No current session for audio callback")
            return
        
        # Route audio to current session
        if event.get('type') == 'inbound_audio' and event.get('call_id') == self.current_session.call_id:
            audio_data = event.get('audio')
            if audio_data:
                logger.debug(f"Routing {len(audio_data)} bytes to session {self.current_session.call_id}")
                await self.current_session.add_inbound_audio(audio_data)
    
    async def _process_outbound_audio(self):
        """Process outbound audio from session to SIP connector."""
        while self.current_session and self.current_session.state != CallState.ENDED:
            try:
                # Get audio from session
                audio_chunk = await self.current_session.get_outbound_audio(timeout=0.1)
                
                if audio_chunk is not None and len(audio_chunk) > 0 and self.sip_connector:
                    # Send to SIP connector
                    await self.sip_connector.send_audio(self.current_session.call_id, audio_chunk)
                
            except Exception as e:
                logger.error(f"Error processing outbound audio: {e}")
                await asyncio.sleep(0.01)
    
    async def end_session(self, call_id: str):
        """End a call session by call_id (for backward compatibility)."""
        if not self.current_session:
            logger.warning(f"Attempted to end non-existent session {call_id}")
            return
        
        if self.current_session.call_id != call_id:
            logger.warning(f"Attempted to end session {call_id}, but current session is {self.current_session.call_id}")
            return
        
        await self.end_current_session()
    
    def get_current_session_info(self) -> Optional[Dict]:
        """Get information about the current session."""
        if not self.current_session:
            return None
        
        return {
            "call_id": self.current_session.call_id,
            "phone_number": self.current_session.phone_number,
            "state": self.current_session.state.value,
            "duration": (datetime.utcnow() - self.current_session.created_at).total_seconds(),
            "metrics": self.current_session.get_metrics()
        }
    
    def get_active_sessions(self) -> List[Dict]:
        """Get list of active sessions (single session for backward compatibility)."""
        session_info = self.get_current_session_info()
        return [session_info] if session_info else []
    
    async def process_audio_for_session(
        self,
        call_id: str,
        audio_chunk: bytes,
        direction: str = "inbound"
    ):
        """Process audio chunk for the current session."""
        if not self.current_session:
            logger.error(f"No active session found for call {call_id}")
            return
        
        if self.current_session.call_id != call_id:
            logger.error(f"Call ID mismatch: expected {self.current_session.call_id}, got {call_id}")
            return
        
        if direction == "inbound":
            await self.current_session.add_inbound_audio(audio_chunk)
        else:
            # Handle outbound audio if needed
            pass
    
    def get_session_metrics(self, call_id: str) -> Optional[Dict]:
        """Get metrics for a specific session."""
        if not self.current_session or self.current_session.call_id != call_id:
            return None
        
        return self.current_session.get_metrics()
    
    def get_current_session_metrics(self) -> Optional[Dict]:
        """Get metrics for the current session."""
        if not self.current_session:
            return None
        
        return self.current_session.get_metrics()
    
    def get_all_metrics(self) -> Dict:
        """Get metrics for the current session."""
        if not self.current_session:
            return {
                "active_calls": 0,
                "average_p95_latency": 0,
                "total_barge_ins": 0,
                "current_session": None
            }
        
        metrics = self.current_session.metrics
        
        return {
            "active_calls": 1,
            "average_p95_latency": metrics.get_p95_latency(),
            "total_barge_ins": metrics.barge_in_count,
            "current_session": self.current_session.get_metrics()
        } 
