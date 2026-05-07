"""SIP connector using PJSUA2 for production-grade telephony."""

import asyncio
import time
import threading
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass
import numpy as np
import pjsua2 as pj
from loguru import logger
from queue import Queue

from app.core.config import settings
from app.audio.jitter_buffer import JitterBuffer, AsyncJitterBuffer


@dataclass
class ActiveCall:
    """Active call information."""
    call_id: str
    phone_number: str
    pjsua_call: Optional[pj.Call] = None
    start_time: float = 0.0
    audio_callback: Optional[Callable] = None
    inbound_queue: Optional[Queue] = None
    outbound_queue: Optional[Queue] = None
    dtmf_digits: Optional[str] = None
    lags: Optional[str] = None
    
    # Jitter buffers for audio processing
    inbound_jitter_buffer: Optional[JitterBuffer] = None
    outbound_jitter_buffer: Optional[JitterBuffer] = None


class Account(pj.Account):
    """Custom Account class to handle incoming calls."""
    
    def __init__(self, sip_connector):
        pj.Account.__init__(self)
        self.sip_connector = sip_connector
    
    def onIncomingCall(self, prm):
        """Handle incoming calls."""
        call = Call(self, prm.callId)
        call_info = call.getInfo()
        
        remote_uri = call_info.remoteUri
        logger.info(f"Incoming call from {remote_uri}")
        
        # Check if there's already an active call
        if self.sip_connector.has_active_call():
            logger.info(f"Rejecting incoming call from {remote_uri} - call {self.sip_connector.current_call.call_id} already active")
            
            # Reject the call with busy signal
            call_op_param = pj.CallOpParam()
            call_op_param.statusCode = 486  # Busy Here
            call.answer(call_op_param)
            return
        
        # Generate call ID
        call_id = f"incoming_{int(time.time() * 1000)}"
        
        # Create jitter buffers if enabled
        inbound_jitter_buffer = None
        outbound_jitter_buffer = None
        
        if settings.enable_jitter_buffer:
            # Create inbound jitter buffer for received audio
            inbound_jitter_buffer = JitterBuffer(
                sample_rate=settings.sample_rate,
                frame_duration_ms=settings.chunk_duration_ms,
                min_buffer_ms=settings.jitter_buffer_min_ms,
                max_buffer_ms=settings.jitter_buffer_max_ms,
                target_buffer_ms=settings.jitter_buffer_target_ms,
                adaptation_threshold=settings.jitter_buffer_adaptation_threshold,
                max_late_packets=settings.jitter_buffer_max_late_packets
            )
            
            # Create outbound jitter buffer for audio to be sent
            outbound_jitter_buffer = JitterBuffer(
                sample_rate=settings.sample_rate,
                frame_duration_ms=settings.chunk_duration_ms,
                min_buffer_ms=settings.jitter_buffer_min_ms,
                max_buffer_ms=settings.jitter_buffer_max_ms,
                target_buffer_ms=settings.jitter_buffer_target_ms,
                adaptation_threshold=settings.jitter_buffer_adaptation_threshold,
                max_late_packets=settings.jitter_buffer_max_late_packets
            )
        
        # Create active call record
        active_call = ActiveCall(
            call_id=call_id,
            phone_number=self._extract_phone_number(remote_uri),
            pjsua_call=call,
            start_time=time.time(),
            inbound_queue=Queue(),
            outbound_queue=Queue(),
            inbound_jitter_buffer=inbound_jitter_buffer,
            outbound_jitter_buffer=outbound_jitter_buffer
        )
        
        # Set as current call
        self.sip_connector.current_call = active_call
        call.user_data = active_call
        
        # Initialize jitter buffer metrics tracking
        self.sip_connector._init_jitter_buffer_metrics_tracking()
        
        # Auto-answer for now (can be made configurable)
        call_op_param = pj.CallOpParam()
        call_op_param.statusCode = 200
        call.answer(call_op_param)
        
        # Start audio processing task
        self.sip_connector._audio_task = asyncio.create_task(
            self.sip_connector._process_call_audio(active_call)
        )
        
        # Notify callbacks
        asyncio.create_task(self.sip_connector._notify_call_callbacks({
            'type': 'incoming_call',
            'call_id': call_id,
            'phone_number': active_call.phone_number,
            'timestamp': time.time()
        }))
    
    def _extract_phone_number(self, uri: str) -> str:
        """Extract phone number from SIP URI."""
        # Format: sip:number@domain or <sip:number@domain>
        if '<' in uri:
            uri = uri.strip('<>')
        if uri.startswith('sip:'):
            uri = uri[4:]
        if '@' in uri:
            return uri.split('@')[0]
        return uri


class Call(pj.Call):
    """Custom Call class to handle media and call events."""
    
    def __init__(self, acc, call_id=pj.PJSUA_INVALID_ID):
        pj.Call.__init__(self, acc, call_id)
        self.account = acc
        self.audio_media = None
        self.user_data: Optional[ActiveCall] = None
    
    def onCallState(self, prm):
        """Handle call state changes."""
        ci = self.getInfo()
        logger.info(f"Call {ci.callIdString} state: {ci.stateText}")
        
        if ci.state == pj.PJSIP_INV_STATE_DISCONNECTED:
            # Call ended - schedule the coroutine in the main event loop
            if self.user_data:
                # Use stored main loop reference
                if self.account.sip_connector._main_loop and not self.account.sip_connector._main_loop.is_closed():
                    try:
                        asyncio.run_coroutine_threadsafe(
                            self.account.sip_connector._handle_call_ended(self.user_data.call_id),
                            self.account.sip_connector._main_loop
                        )
                    except Exception as e:
                        logger.warning(f"Error scheduling call cleanup: {e}")
                else:
                    logger.warning(f"No main event loop available to handle call ended for {self.user_data.call_id}")
    
    def onCallMediaState(self, prm):
        """Handle media state changes."""
        ci = self.getInfo()
        
        try:
            for mi in ci.media:
                if mi.type == pj.PJMEDIA_TYPE_AUDIO and mi.status == pj.PJSUA_CALL_MEDIA_ACTIVE:
                
                    if ci.state == pj.PJSIP_INV_STATE_EARLY:
                        logger.info(f"Ringing...")

                    elif ci.state == pj.PJSIP_INV_STATE_CONFIRMED:
                        # Send DTMF digits if available (only once)
                        if self.user_data and self.user_data.dtmf_digits and not hasattr(self.user_data, 'dtmf_sent'):
                            try:
                                # Mark as being processed to prevent duplicate sends
                                self.user_data.dtmf_sent = True
                                
                                # Schedule DTMF sending with delays
                                dtmf_thread = threading.Thread(
                                    target=self._send_dtmf_with_delays,
                                    args=(self.user_data.dtmf_digits, self.user_data.lags),
                                    daemon=True
                                )
                                dtmf_thread.start()

                            except Exception as e:
                                logger.error(f"Failed to send DTMF: {e}")

                        # Get audio media (only if not already connected)
                        if self.user_data and not hasattr(self.user_data, 'audio_connected'):
                            call_aud_media = self.getAudioMedia(mi.index)
                            # Create custom audio device for processing
                            audio_dev = AudioDevice(self.user_data)
                            # Microphone -> call (outbound audio)
                            audio_dev.startTransmit(call_aud_media)
                            # Call -> speaker (inbound audio) 
                            call_aud_media.startTransmit(audio_dev)
                            self.audio_media = audio_dev
                            self.user_data.audio_connected = True
                            logger.info(f"Audio media connected for call {self.user_data.call_id}")
        
        except Exception as e:
            logger.error(f"Failed to connect audio media: {e}")

    def _send_dtmf_with_delays(self, dtmf_digits: str, lags: Optional[str]):
        """Send DTMF digits with specified delays between them."""
        try:
            pj.Endpoint.instance().libRegisterThread("dtmf_thread")

            logger.info(f"Starting DTMF sending function for digits: {dtmf_digits}")
            
            if not lags:
                # No delays specified, send all at once
                self.dialDtmf(dtmf_digits)
                logger.info(f"Sent DTMF digits immediately: {dtmf_digits}")
                return
            
            # Parse lags and digits
            lag_parts = lags.split(',')
            digit_parts = list(dtmf_digits)
            
            logger.info(f"Sending DTMF with timing - digits: {digit_parts}, lags: {lag_parts}")
            
            # Send each digit with corresponding delay
            for i, digit in enumerate(digit_parts):
                logger.info(f"Processing digit {i+1}/{len(digit_parts)}: '{digit}'")
                
                if i < len(lag_parts):
                    try:
                        delay = float(lag_parts[i])
                        if delay > 0:
                            logger.info(f"Waiting {delay} seconds before sending digit '{digit}'")
                            time.sleep(delay)
                            logger.info(f"Finished waiting for digit '{digit}'")
                    except ValueError:
                        logger.warning(f"Invalid lag value: {lag_parts[i]}, using no delay")
                
                # Send the digit
                logger.info(f"About to send DTMF digit: '{digit}'")
                self.dialDtmf(digit)
                logger.info(f"Sent DTMF digit: '{digit}'")
            
            logger.info(f"Completed sending all DTMF digits: {dtmf_digits}")
            
        except Exception as e:
            logger.error(f"Error in delayed DTMF sending: {e}")
            logger.exception("Full traceback:")
            # Fallback to sending all digits at once
            self.dialDtmf(dtmf_digits)


class AudioDevice(pj.AudioMediaPort):
    """Custom audio device for processing audio streams."""
    
    def __init__(self, active_call: ActiveCall):
        pj.AudioMediaPort.__init__(self)
        self.active_call = active_call
        
        # Create port using the correct PJSUA2 method
        port_name = f"AudioDevice_{active_call.call_id}"
        
        # Create audio format for the port
        fmt = pj.MediaFormatAudio()
        fmt.init(
            pj.PJMEDIA_FORMAT_PCM,  # PCM format
            settings.sample_rate,
            1,
            settings.chunk_duration_ms * 1000,  # Convert ms to microseconds
            16,
            settings.sample_rate * 16,  # bits per second
            settings.sample_rate * 16
        )
        
        # Create the port using PJSUA2's method
        try:
            self.createPort(port_name, fmt)
            logger.info(f"Created audio port: {port_name}")
        except Exception as e:
            logger.error(f"Failed to create audio port: {e}")
            raise
    
    def onFrameRequested(self, frame):
        """Called when output frame is needed (outbound audio)."""
        audio_data = None
        
        try:
            # Use jitter buffer if available, otherwise fall back to queue
            if self.active_call.outbound_jitter_buffer:
                # Get audio from jitter buffer with smooth timing
                audio_data = self.active_call.outbound_jitter_buffer.get_packet(timeout=0.001)
                if audio_data:
                    logger.debug(f"Jitter buffer provided audio: {len(audio_data)} bytes -> {frame.size} bytes")
            elif self.active_call.outbound_queue and not self.active_call.outbound_queue.empty():
                # Fallback to direct queue access
                audio_data = self.active_call.outbound_queue.get_nowait()
                if audio_data:
                    logger.info(f"Queue provided audio: {len(audio_data)} bytes -> {frame.size} bytes")

            # If we have audio data, process it
            if audio_data is not None:
                frame.type = pj.PJMEDIA_FRAME_TYPE_AUDIO
                audio_buffer = pj.ByteVector()

                # Ensure we have exactly frame.size bytes
                if len(audio_data) >= frame.size:
                    # Trim if too large
                    trimmed_audio = audio_data[:frame.size]
                else:
                    # Pad with silence if too small
                    trimmed_audio = audio_data + b'\x00' * (frame.size - len(audio_data))

                audio_buffer.resize(len(trimmed_audio))
                for i, byte_val in enumerate(trimmed_audio):
                    audio_buffer[i] = byte_val
                frame.buf = audio_buffer
                frame.size = len(trimmed_audio)
                
                return
            
        except Exception as e:
            logger.warning(f"Error getting outbound audio: {e}")
        
        # Generate silence if no audio available
        frame.type = pj.PJMEDIA_FRAME_TYPE_AUDIO
        silence_buffer = pj.ByteVector()
        silence_buffer.resize(frame.size)
        frame.buf = silence_buffer
    
    def onFrameReceived(self, frame):
        """Called when this port receives a frame."""
        try:
            if frame.type == pj.PJMEDIA_FRAME_TYPE_AUDIO and frame.size > 0:
                logger.debug(f"Received audio frame: size={frame.size} bytes")
                
                # Convert ByteVector to Python bytes
                audio_bytes = bytes(frame.buf[:frame.size])
                timestamp = time.time()
                
                # Use jitter buffer if available, otherwise fall back to queue
                if self.active_call.inbound_jitter_buffer:
                    # Add to jitter buffer for smooth playback
                    success = self.active_call.inbound_jitter_buffer.put_packet(audio_bytes, timestamp)
                    if success:
                        logger.debug(f"Added audio to jitter buffer for call {self.active_call.call_id}")
                    else:
                        logger.debug(f"Jitter buffer rejected packet for call {self.active_call.call_id}")
                elif self.active_call.inbound_queue:
                    # Fallback to direct queue
                    try:
                        self.active_call.inbound_queue.put_nowait(audio_bytes)
                        logger.debug(f"Queued audio for call {self.active_call.call_id}")
                    except:
                        logger.warning(f"Failed to queue audio - queue might be full")
                        pass  # Queue might be full, drop the frame
        except Exception as e:
            logger.warning(f"Error processing received audio: {e}")


class SIPConnector:
    """PJSUA2-based SIP connector for single call telephony."""
    
    def __init__(self):
        """Initialize SIP connector."""
        self.ep: Optional[pj.Endpoint] = None
        self.account: Optional[Account] = None
        self.current_call: Optional[ActiveCall] = None
        self._connected = False
        self._pjsua_thread: Optional[threading.Thread] = None
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None  # Store main loop reference
        
        # Audio processing
        self.sample_rate = settings.sample_rate
        self.chunk_size = settings.chunk_size
        
        # Callbacks
        self.call_callbacks: List[Callable] = []
        self.audio_callbacks: List[Callable] = []
        
        # Audio processing task (single task for single call)
        self._audio_task: Optional[asyncio.Task] = None
        
        logger.info("SIPConnector (PJSUA2) created for single call operation")
    
    def has_active_call(self) -> bool:
        """Check if there's currently an active call."""
        return self.current_call is not None
    
    async def connect(self):
        """Connect to SIP server."""
        if self._connected:
            return
        
        # Store reference to the main event loop
        self._main_loop = asyncio.get_running_loop()
        
        logger.info("Connecting to SIP server using PJSUA2...")
        
        # TEMPORARY: Skip PJSUA2 initialization on macOS due to segfault
        import platform
        if platform.system() == "Darwin":
            logger.warning("PJSUA2 initialization skipped on macOS - SIP functionality disabled")
            logger.warning("This is a known issue with PJSIP on macOS Sequoia")
            self._connected = True
            return
        
        try:
            # Create endpoint
            self.ep = pj.Endpoint()
            self.ep.libCreate()
            
            # Configure endpoint
            ep_cfg = pj.EpConfig()
            ep_cfg.uaConfig.threadCnt = 1
            ep_cfg.uaConfig.mainThreadOnly = False
            ep_cfg.logConfig.level = 3  # Warning level
            ep_cfg.logConfig.consoleLevel = 3
            
            # Configure STUN server in UA config (correct way for pjsua2)
            if settings.stun_server:
                ep_cfg.uaConfig.stunServer.append(settings.stun_server)
                logger.info(f"Configured STUN server: {settings.stun_server}")
            
            self.ep.libInit(ep_cfg)

            # For no audio device, set null device
            self.ep.audDevManager().setNullDev()
            
            # Create multiple transports for better compatibility
            transports_created = []

            try:
                # Create UDP transport (primary)
                udp_cfg = pj.TransportConfig()
                udp_cfg.port = 0  # Let system choose port
                udp_transport = self.ep.transportCreate(pj.PJSIP_TRANSPORT_UDP, udp_cfg)
                transports_created.append(("UDP", udp_transport))
                logger.info("Created UDP transport")
                
                # Create TCP transport (required for large messages)
                try:
                    tcp_cfg = pj.TransportConfig()
                    tcp_cfg.port = 0  # Let system choose port
                    tcp_transport = self.ep.transportCreate(pj.PJSIP_TRANSPORT_TCP, tcp_cfg)
                    transports_created.append(("TCP", tcp_transport))
                    logger.success("Created TCP transport - automatic switching enabled")
                except Exception as tcp_err:
                    logger.error(f"TCP transport creation failed: {tcp_err}")
                    logger.warning("Large SIP messages may fail without TCP transport")
                    
            except Exception as e:
                logger.error(f"Transport creation failed: {e}")
                if not transports_created:
                    raise RuntimeError("No transports could be created")

            logger.info(f"Successfully created {len(transports_created)} transports: {[t[0] for t in transports_created]}")

            # Start endpoint
            self.ep.libStart()
            logger.info("PJSUA2 endpoint started")
            
            # Configure account
            acc_cfg = pj.AccountConfig()
            acc_cfg.idUri = f"sip:{settings.sip_username}@{settings.sip_domain}"
            acc_cfg.regConfig.registrarUri = f"sip:{settings.sip_proxy}:{settings.sip_port}"
            acc_cfg.transportId = udp_transport # Use the first transport for registration
            
            # Credentials
            cred = pj.AuthCredInfo()
            cred.scheme = "digest"
            cred.realm = "*"
            cred.username = settings.sip_username
            cred.dataType = pj.PJSIP_CRED_DATA_PLAIN_PASSWD
            cred.data = settings.sip_password
            
            acc_cfg.sipConfig.authCreds.append(cred)
            
            # Enhanced NAT config for better compatibility
            acc_cfg.natConfig.iceEnabled = settings.enable_ice
            acc_cfg.natConfig.sdpNatRewriteUse = True
            
            # Enable STUN usage only if STUN server is configured
            if settings.stun_server:
                acc_cfg.natConfig.sipStunUse = pj.PJSUA_STUN_USE_DEFAULT
                acc_cfg.natConfig.mediaStunUse = pj.PJSUA_STUN_USE_DEFAULT
            
            acc_cfg.natConfig.iceAlwaysUpdate = True
            acc_cfg.natConfig.iceAggressiveNomination = True
            
            # Force contact rewrite for better NAT traversal
            acc_cfg.natConfig.contactRewriteUse = True
            acc_cfg.natConfig.contactUseSrcPort = True
            
            # Create account
            self.account = Account(self)
            self.account.create(acc_cfg)
            
            # Wait for registration
            await self._wait_for_registration()
            
            self._connected = True
            logger.info("Connected to SIP server successfully")
            
        except Exception as e:
            logger.error(f"Failed to connect to SIP server: {e}")
            if self.ep:
                self.ep.libDestroy()
            raise
    
    async def disconnect(self):
        """Disconnect from SIP server."""
        logger.info("Disconnecting from SIP server...")
        
        # End active call if exists
        if self.current_call:
            await self.end_current_call()
        
        # Stop audio task
        if self._audio_task:
            self._audio_task.cancel()
        
        # Shutdown account
        if self.account:
            self.account.shutdown()
        
        # Destroy endpoint
        if self.ep:
            self.ep.libDestroy()
        
        self._connected = False
        logger.info("Disconnected from SIP server")
    
    async def _wait_for_registration(self, timeout: float = 10.0):
        """Wait for SIP registration."""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            info = self.account.getInfo()
            if info.regStatus == pj.PJSIP_SC_OK:
                logger.info("SIP registration successful")
                return
            await asyncio.sleep(0.1)
        
        raise TimeoutError("SIP registration timeout")
    
    async def place_call(self,
                        call_id: str,
                        phone_number: str,
                        spoof_number: Optional[str] = None,
                        dtmf_digits: Optional[str] = None,
                        lags: Optional[str] = None) -> Dict[str, Any]:
        """Place an outbound call."""
        if not self._connected:
            raise RuntimeError("SIP connector not connected")
        
        # Check if there's already an active call
        if self.has_active_call():
            raise RuntimeError(f"Cannot place call - call {self.current_call.call_id} is already active")
        
        logger.info(f"Placing call to {phone_number} (ID: {call_id}) with digits {dtmf_digits} and lags {lags}")
        
        try:
            # Use explicit transport and proxy instead of domain resolution
            # This avoids DNS SRV lookup issues
            sip_uri = f"sip:{phone_number}@{settings.sip_proxy}:{settings.sip_port}"
            
            # Alternative: If you want to be more explicit about the transport
            # sip_uri = f"sip:{phone_number}@{settings.sip_proxy}:{settings.sip_port};transport=udp"
            
            logger.info(f"Using SIP URI: {sip_uri}")
            logger.info(f"Account status: {self.account.getInfo().regStatus}")
            
            # Create call
            call = Call(self.account)
            call_param = pj.CallOpParam()
            
            # Set caller ID if provided
            if spoof_number:
                # Add P-Asserted-Identity header for caller ID
                hdr = pj.SipHeader()
                hdr.hName = "P-Asserted-Identity"
                hdr.hValue = f"<sip:{spoof_number}@{settings.sip_domain}>"
                call_param.txOption.headers.append(hdr)
                logger.info(f"Set caller ID: {spoof_number}")
            
            # Make the call with detailed logging
            logger.info("Initiating SIP call...")
            call.makeCall(sip_uri, call_param)
            
            # Create active call record
            if dtmf_digits and lags:
                active_call = ActiveCall(
                    call_id=call_id,
                    phone_number=phone_number,
                    pjsua_call=call,
                    dtmf_digits=dtmf_digits,
                    lags=lags,
                    start_time=time.time(),
                    inbound_queue=Queue(),
                    outbound_queue=Queue()
                )
            else:
                active_call = ActiveCall(
                    call_id=call_id,
                    phone_number=phone_number,
                    pjsua_call=call,
                    start_time=time.time(),
                    inbound_queue=Queue(),
                    outbound_queue=Queue()
                )
            
            call.user_data = active_call
            self.current_call = active_call
            
            # Start audio processing task
            self._audio_task = asyncio.create_task(
                self._process_call_audio(active_call)
            )
            
            # Notify callbacks
            await self._notify_call_callbacks({
                'type': 'outbound_call_started',
                'call_id': call_id,
                'phone_number': phone_number,
                'timestamp': time.time()
            })
            
            logger.success(f"Call {call_id} initiated successfully")
            return {
                'status': 'calling',
                'call_id': call_id,
                'phone_number': phone_number
            }
            
        except Exception as e:
            logger.error(f"Failed to place call: {e}")
            if hasattr(self, 'current_call') and self.current_call:
                self.current_call = None
            raise
    
    async def end_current_call(self):
        """End the current active call."""
        if not self.current_call:
            logger.warning("Attempted to end call when none exists")
            return
        
        call_id = self.current_call.call_id
        logger.info(f"Ending call {call_id}")
        self.user_data.dtmf_sent = False
        
        try:
            # Cancel audio processing task
            if self._audio_task and not self._audio_task.done():
                self._audio_task.cancel()
                try:
                    await self._audio_task
                except asyncio.CancelledError:
                    pass
            
            # Hangup the call if still active
            if self.current_call.pjsua_call:
                try:
                    call_info = self.current_call.pjsua_call.getInfo()
                    if call_info.state not in [pj.PJSIP_INV_STATE_DISCONNECTED]:
                        call_op_param = pj.CallOpParam()
                        self.current_call.pjsua_call.hangup(call_op_param)
                        logger.info(f"Hung up call {call_id}")
                except Exception as e:
                    logger.info(f"Call {call_id} already terminated, skipping hangup: {e}")
            
            # Notify call callbacks about call end
            await self._notify_call_callbacks({
                'type': 'call_ended',
                'call_id': call_id,
                'timestamp': time.time()
            })
        
        finally:
            # Always clear current call reference
            self.current_call = None
            logger.info(f"Cleared current call reference for {call_id}")
    
    async def end_call(self, call_id: str):
        """End an active call by call_id (for backward compatibility)."""
        if not self.current_call:
            logger.warning(f"Attempted to end non-existent call: {call_id}")
            return
        
        if self.current_call.call_id != call_id:
            logger.warning(f"Attempted to end call {call_id}, but current call is {self.current_call.call_id}")
            return
        
        await self.end_current_call()
    
    async def _handle_call_ended(self, call_id: str):
        """Handle call ended event from PJSUA2."""
        if self.current_call and self.current_call.call_id == call_id:
            await self.end_current_call()
    
    async def _process_call_audio(self, active_call: ActiveCall):
        """Process audio for the active call."""
        logger.info(f"Starting audio processing for call {active_call.call_id}")
        logger.info(f"Audio callbacks registered: {len(self.audio_callbacks)}")
        logger.info(f"Jitter buffer enabled: {active_call.inbound_jitter_buffer is not None}")

        # Import websocket manager
        from app.services.core.websocket_manager import conversation_websocket_manager
        
        # Metrics update counter
        metrics_update_counter = 0
        
        try:
            while self.current_call and self.current_call.call_id == active_call.call_id:
                # Process inbound audio
                audio_data = None
                
                # Use jitter buffer if available, otherwise fall back to queue
                if active_call.inbound_jitter_buffer:
                    try:
                        audio_data = active_call.inbound_jitter_buffer.get_packet(timeout=0.01)
                        if audio_data:
                            logger.debug(f"Jitter buffer provided audio: {len(audio_data)} bytes")
                    except Exception as e:
                        logger.debug(f"Error getting audio from jitter buffer: {e}")
                elif active_call.inbound_queue and not active_call.inbound_queue.empty():
                    try:
                        audio_data = active_call.inbound_queue.get_nowait()
                        logger.debug(f"Queue provided audio: {len(audio_data)} bytes")
                    except Exception as e:
                        logger.debug(f"Error getting audio from queue: {e}")
                
                # Process audio if available
                if audio_data:
                    try:
                        # Stream to WebSocket clients
                        await conversation_websocket_manager.broadcast_audio_chunk(
                            active_call.call_id, audio_data, "inbound"
                        )

                        # Notify audio callbacks
                        await self._notify_audio_callbacks({
                            'type': 'inbound_audio',
                            'call_id': active_call.call_id,
                            'audio': audio_data,
                            'timestamp': time.time()
                        })
                    except Exception as e:
                        logger.error(f"Error processing audio chunk: {e}")
                
                # Update jitter buffer metrics periodically (every 100 iterations ≈ 1 second)
                metrics_update_counter += 1
                if metrics_update_counter >= 100:
                    self._update_jitter_buffer_metrics()
                    metrics_update_counter = 0
                
                # Small delay to prevent CPU spinning
                await asyncio.sleep(0.01)
                
        except asyncio.CancelledError:
            logger.info(f"Audio processing cancelled for call {active_call.call_id}")
        except Exception as e:
            logger.error(f"Error processing call audio: {e}")
    
    async def send_audio(self, call_id: str, audio_data: np.ndarray):
        """Send audio to the active call."""
        if not self.current_call or self.current_call.call_id != call_id:
            logger.warning(f"Cannot send audio - no active call or call ID mismatch")
            return
        
        try:
            # Audio should already be bytes from call session
            if isinstance(audio_data, bytes):
                audio_bytes = audio_data
            elif isinstance(audio_data, np.ndarray):
                # Fallback conversion if still numpy
                audio_bytes = audio_data.tobytes()
            else:
                audio_bytes = audio_data
            
            # Stream to WebSocket clients
            await conversation_websocket_manager.broadcast_audio_chunk(
                active_call.call_id, audio_bytes, "outbound"
            )
            
            # Use jitter buffer if available, otherwise fall back to queue
            if self.current_call.outbound_jitter_buffer:
                timestamp = time.time()
                success = self.current_call.outbound_jitter_buffer.put_packet(audio_bytes, timestamp)
                if success:
                    logger.debug(f"Added {len(audio_bytes)} bytes to outbound jitter buffer")
                else:
                    logger.warning(f"Outbound jitter buffer rejected audio packet")
            elif self.current_call.outbound_queue:
                self.current_call.outbound_queue.put_nowait(audio_bytes)
                logger.debug(f"Added {len(audio_bytes)} bytes to outbound queue")
            
        except Exception as e:
            logger.warning(f"Failed to send outbound audio: {e}")
    
    def add_call_callback(self, callback: Callable):
        """Add callback for call events."""
        self.call_callbacks.append(callback)
    
    def add_audio_callback(self, callback: Callable):
        """Add callback for audio events."""
        self.audio_callbacks.append(callback)
    
    def get_jitter_buffer_stats(self) -> Optional[Dict[str, Any]]:
        """Get comprehensive jitter buffer statistics."""
        if not self.current_call:
            return None
        
        stats = {
            'call_id': self.current_call.call_id,
            'inbound_jitter_buffer': None,
            'outbound_jitter_buffer': None
        }
        
        # Get inbound jitter buffer stats
        if self.current_call.inbound_jitter_buffer:
            inbound_stats = self.current_call.inbound_jitter_buffer.get_stats()
            stats['inbound_jitter_buffer'] = inbound_stats
        
        # Get outbound jitter buffer stats  
        if self.current_call.outbound_jitter_buffer:
            outbound_stats = self.current_call.outbound_jitter_buffer.get_stats()
            stats['outbound_jitter_buffer'] = outbound_stats
        
        return stats
    
    def _update_jitter_buffer_metrics(self):
        """Update Prometheus metrics from jitter buffer statistics."""
        try:
            from app.core.state import get_metrics_collector
            
            metrics = get_metrics_collector()
            if not metrics or not self.current_call:
                return
            
            # Update inbound jitter buffer metrics
            if self.current_call.inbound_jitter_buffer:
                inbound_stats = self.current_call.inbound_jitter_buffer.get_stats()
                
                metrics.jitter_buffer_size.labels(direction='inbound').set(
                    inbound_stats['current_buffer_size']
                )
                
                # Increment counters (these track total counts since start)
                if hasattr(self, '_last_inbound_underruns'):
                    new_underruns = inbound_stats['buffer_underruns'] - self._last_inbound_underruns
                    if new_underruns > 0:
                        metrics.jitter_buffer_underruns.labels(direction='inbound')._value._value += new_underruns
                
                if hasattr(self, '_last_inbound_overruns'):
                    new_overruns = inbound_stats['buffer_overruns'] - self._last_inbound_overruns
                    if new_overruns > 0:
                        metrics.jitter_buffer_overruns.labels(direction='inbound')._value._value += new_overruns
                
                if hasattr(self, '_last_inbound_dropped'):
                    new_dropped = inbound_stats['packets_dropped'] - self._last_inbound_dropped
                    if new_dropped > 0:
                        metrics.jitter_buffer_packets_dropped.labels(direction='inbound')._value._value += new_dropped
                
                # Record jitter measurement
                if inbound_stats['average_jitter_ms'] > 0:
                    metrics.network_jitter.observe(inbound_stats['average_jitter_ms'] / 1000.0)
                
                # Track adaptation count
                if hasattr(self, '_last_inbound_adaptations'):
                    new_adaptations = inbound_stats['adaptation_count'] - self._last_inbound_adaptations
                    if new_adaptations > 0:
                        metrics.jitter_buffer_adaptation.labels(direction='inbound')._value._value += new_adaptations
                
                # Update tracking variables
                self._last_inbound_underruns = inbound_stats['buffer_underruns']
                self._last_inbound_overruns = inbound_stats['buffer_overruns']
                self._last_inbound_dropped = inbound_stats['packets_dropped']
                self._last_inbound_adaptations = inbound_stats['adaptation_count']
            
            # Update outbound jitter buffer metrics
            if self.current_call.outbound_jitter_buffer:
                outbound_stats = self.current_call.outbound_jitter_buffer.get_stats()
                
                metrics.jitter_buffer_size.labels(direction='outbound').set(
                    outbound_stats['current_buffer_size']
                )
                
                # Similar incremental tracking for outbound
                if hasattr(self, '_last_outbound_underruns'):
                    new_underruns = outbound_stats['buffer_underruns'] - self._last_outbound_underruns
                    if new_underruns > 0:
                        metrics.jitter_buffer_underruns.labels(direction='outbound')._value._value += new_underruns
                
                if hasattr(self, '_last_outbound_overruns'):
                    new_overruns = outbound_stats['buffer_overruns'] - self._last_outbound_overruns
                    if new_overruns > 0:
                        metrics.jitter_buffer_overruns.labels(direction='outbound')._value._value += new_overruns
                
                if hasattr(self, '_last_outbound_dropped'):
                    new_dropped = outbound_stats['packets_dropped'] - self._last_outbound_dropped
                    if new_dropped > 0:
                        metrics.jitter_buffer_packets_dropped.labels(direction='outbound')._value._value += new_dropped
                
                if hasattr(self, '_last_outbound_adaptations'):
                    new_adaptations = outbound_stats['adaptation_count'] - self._last_outbound_adaptations
                    if new_adaptations > 0:
                        metrics.jitter_buffer_adaptation.labels(direction='outbound')._value._value += new_adaptations
                
                # Update tracking variables
                self._last_outbound_underruns = outbound_stats['buffer_underruns']
                self._last_outbound_overruns = outbound_stats['buffer_overruns']
                self._last_outbound_dropped = outbound_stats['packets_dropped']
                self._last_outbound_adaptations = outbound_stats['adaptation_count']
                
        except Exception as e:
            logger.debug(f"Error updating jitter buffer metrics: {e}")
    
    def _init_jitter_buffer_metrics_tracking(self):
        """Initialize tracking variables for jitter buffer metrics."""
        if self.current_call:
            if self.current_call.inbound_jitter_buffer:
                self._last_inbound_underruns = 0
                self._last_inbound_overruns = 0
                self._last_inbound_dropped = 0
                self._last_inbound_adaptations = 0
            
            if self.current_call.outbound_jitter_buffer:
                self._last_outbound_underruns = 0
                self._last_outbound_overruns = 0
                self._last_outbound_dropped = 0
                self._last_outbound_adaptations = 0
    
    async def _notify_call_callbacks(self, event: Dict[str, Any]):
        """Notify all call callbacks."""
        for callback in self.call_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in call callback: {e}")
    
    async def _notify_audio_callbacks(self, event: Dict[str, Any]):
        """Notify all audio callbacks."""
        for callback in self.audio_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Error in audio callback: {e}")
    
    def get_current_call_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the current call."""
        if not self.current_call:
            return None
        
        call_info = {
            'call_id': self.current_call.call_id,
            'phone_number': self.current_call.phone_number,
            'duration': time.time() - self.current_call.start_time,
            'state': 'ACTIVE'
        }
        
        # Get call state from PJSUA2 if available
        if self.current_call.pjsua_call:
            try:
                info = self.current_call.pjsua_call.getInfo()
                call_info['state'] = info.stateText
            except:
                pass
        
        return call_info
    
    def get_active_calls(self) -> List[Dict[str, Any]]:
        """Get list of active calls (single call for backward compatibility)."""
        call_info = self.get_current_call_info()
        return [call_info] if call_info else []
    
    def get_status(self) -> Dict[str, Any]:
        """Get SIP connector status."""
        status = {
            'connected': self._connected,
            'registered': False,
            'active_calls': len(self.active_calls),
            'sip_server': settings.sip_proxy
        }
        
        # Check registration status
        if self.account:
            try:
                info = self.account.getInfo()
                status['registered'] = (info.regStatus == pj.PJSIP_SC_OK)
                status['reg_status_text'] = info.regStatusText
            except:
                pass
        
        return status 