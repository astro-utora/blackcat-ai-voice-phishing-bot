"""Voice cloning service module."""
import os
import logging
import tempfile
import shutil
from typing import Dict, List, Optional, Tuple
from werkzeug.utils import secure_filename
from elevenlabs import VoiceSettings, Voice

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a', 'ogg', 'flac'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

class VoiceCloneService:
    """Service for handling voice cloning operations."""
    
    def __init__(self, tts_service, voices_dir: str = None):
        self.tts_service = tts_service
        self.voices_dir = voices_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
            'data', 'voices'
        )
        os.makedirs(self.voices_dir, exist_ok=True)
        
    def allowed_file(self, filename: str) -> bool:
        """Check if file extension is allowed."""
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    
    def validate_file_size(self, file_size: int) -> bool:
        """Check if file size is within limits."""
        return file_size <= MAX_FILE_SIZE
    
    def save_voice_sample(self, file, filename: str) -> str:
        """Save uploaded voice sample to disk."""
        # Secure the filename
        safe_filename = secure_filename(filename)
        
        # Generate unique filename to avoid conflicts
        base_name = os.path.splitext(safe_filename)[0]
        extension = os.path.splitext(safe_filename)[1]
        counter = 0
        final_filename = safe_filename
        
        while os.path.exists(os.path.join(self.voices_dir, final_filename)):
            counter += 1
            final_filename = f"{base_name}_{counter}{extension}"
        
        filepath = os.path.join(self.voices_dir, final_filename)
        file.save(filepath)
        
        logger.info(f"Saved voice sample: {filepath}")
        return filepath
    
    def clone_voice(self, name: str, voice_files: List[str], 
                   description: str = None, labels: Dict = None) -> Dict:
        """Clone a voice using the provided audio files."""
        if not self.tts_service.is_configured():
            raise ValueError("API key not configured")
        
        if not voice_files:
            raise ValueError("At least one voice file is required")
        
        try:
            # Check if all files exist
            for file_path in voice_files:
                if not os.path.exists(file_path):
                    raise ValueError(f"Voice file not found: {file_path}")
            
            logger.info(f"Cloning voice '{name}' with {len(voice_files)} files")
            
            # Add voice to ElevenLabs
            voice = self.tts_service.client.voices.add(
                name=name,
                description=description or f"Cloned voice: {name}",
                files=voice_files,
                labels=labels or {"cloned": "true"}
            )
            
            return {
                "voice_id": voice.voice_id,
                "name": voice.name,
                "status": "success",
                "message": f"Voice '{name}' cloned successfully"
            }
            
        except Exception as e:
            logger.error(f"Error cloning voice: {e}")
            raise
    
    def instant_clone_voice(self, name: str, voice_file: str, 
                          description: str = None) -> Dict:
        """Instantly clone a voice using a single audio file."""
        return self.clone_voice(
            name=name,
            voice_files=[voice_file],
            description=description or f"Instant clone: {name}",
            labels={"instant_clone": "true"}
        )
    
    def professional_clone_voice(self, name: str, voice_files: List[str],
                               description: str = None) -> Dict:
        """Create a professional voice clone using multiple samples."""
        if len(voice_files) < 3:
            raise ValueError("Professional cloning requires at least 3 voice samples")
        
        return self.clone_voice(
            name=name,
            voice_files=voice_files,
            description=description or f"Professional clone: {name}",
            labels={"professional_clone": "true"}
        )
    
    def get_cloned_voices(self) -> List[Dict]:
        """Get list of cloned voices from the user's account."""
        if not self.tts_service.is_configured():
            raise ValueError("API key not configured")
        
        try:
            voices = self.tts_service.get_voices()
            cloned_voices = []
            
            for voice in voices:
                # Check if voice is cloned (has cloned label or is not pre-made)
                if voice.get('category') == 'cloned' or \
                   (voice.get('labels') and voice['labels'].get('use_case') == 'cloned'):
                    cloned_voices.append({
                        "voice_id": voice['voice_id'],
                        "name": voice['name'],
                        "description": voice.get('description', ''),
                        "labels": voice.get('labels', {}),
                        "category": voice.get('category', 'cloned')
                    })
            
            return cloned_voices
        except Exception as e:
            logger.error(f"Error fetching cloned voices: {e}")
            raise
    
    def delete_cloned_voice(self, voice_id: str) -> Dict:
        """Delete a cloned voice."""
        if not self.tts_service.is_configured():
            raise ValueError("API key not configured")
        
        try:
            self.tts_service.client.voices.delete(voice_id)
            
            return {
                "status": "success",
                "message": f"Voice {voice_id} deleted successfully"
            }
        except Exception as e:
            logger.error(f"Error deleting voice: {e}")
            raise
    
    def get_voice_samples(self) -> List[Dict]:
        """Get list of voice samples stored locally."""
        samples = []
        
        try:
            for filename in os.listdir(self.voices_dir):
                if self.allowed_file(filename):
                    filepath = os.path.join(self.voices_dir, filename)
                    file_size = os.path.getsize(filepath)
                    
                    samples.append({
                        "filename": filename,
                        "path": filepath,
                        "size": file_size,
                        "size_mb": round(file_size / (1024 * 1024), 2)
                    })
            
            return sorted(samples, key=lambda x: x['filename'])
        except Exception as e:
            logger.error(f"Error listing voice samples: {e}")
            return []
    
    def delete_voice_sample(self, filename: str) -> bool:
        """Delete a voice sample from local storage."""
        try:
            filepath = os.path.join(self.voices_dir, secure_filename(filename))
            if os.path.exists(filepath):
                os.remove(filepath)
                logger.info(f"Deleted voice sample: {filepath}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting voice sample: {e}")
            return False