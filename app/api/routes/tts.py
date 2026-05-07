"""API routes for the TTS application."""
from flask import Blueprint, request, jsonify, send_file
import logging
import os
import io
from typing import Dict
from werkzeug.utils import secure_filename
from ..utils.config import MODELS, VOICE_PRESETS

logger = logging.getLogger(__name__)

def create_api_blueprint(tts_service, persona_service, voice_clone_service=None, 
                        recordings_service=None, audio_mixing_service=None):
    """Create API blueprint with injected services."""
    api = Blueprint('api', __name__)
    
    @api.route('/voices', methods=['GET'])
    def get_voices():
        """Get available voices from ElevenLabs."""
        if not tts_service.is_configured():
            return jsonify({"error": "API key not configured"}), 400
        
        try:
            voices = tts_service.get_voices()
            return jsonify({"voices": voices})
        except Exception as e:
            logger.error(f"Error fetching voices: {e}")
            return jsonify({"error": str(e)}), 500
    
    @api.route('/models', methods=['GET'])
    def get_models():
        """Get available TTS models."""
        return jsonify({"models": MODELS})
    
    @api.route('/presets', methods=['GET'])
    def get_presets():
        """Get voice settings presets."""
        return jsonify({"presets": VOICE_PRESETS})
    
    @api.route('/personas', methods=['GET'])
    def get_personas():
        """Get available personas."""
        personas_list = persona_service.get_personas_list()
        return jsonify({"personas": personas_list})
    
    @api.route('/pretexts', methods=['GET'])
    def get_pretexts():
        """Get available pretexts."""
        pretexts_list = persona_service.get_pretexts_list()
        return jsonify({"pretexts": pretexts_list})
    
    @api.route('/persona/<persona_id>', methods=['GET'])
    def get_persona_details(persona_id):
        """Get detailed information about a specific persona."""
        persona = persona_service.get_persona(persona_id)
        if not persona:
            return jsonify({"error": "Persona not found"}), 404
        
        return jsonify({
            "id": persona_id,
            "persona": persona
        })
    
    @api.route('/pretext/<pretext_id>', methods=['GET'])
    def get_pretext_details(pretext_id):
        """Get detailed information about a specific pretext."""
        pretext = persona_service.get_pretext(pretext_id)
        if not pretext:
            return jsonify({"error": "Pretext not found"}), 404
        
        return jsonify({
            "id": pretext_id,
            "pretext": pretext
        })
    
    @api.route('/voice_persona_mappings', methods=['GET'])
    def get_voice_persona_mappings():
        """Get voice to persona mappings."""
        mappings = persona_service.get_voice_persona_mappings()
        return jsonify({"mappings": mappings})
    
    @api.route('/generate', methods=['POST'])
    def generate_speech():
        """Generate speech from text."""
        if not tts_service.is_configured():
            return jsonify({"error": "API key not configured"}), 400
        
        try:
            data = request.get_json()
            text = data.get('text', '')
            voice_id = data.get('voice_id', 'EXAVITQu4vr4xnSDxMaL')  # Default to Sarah
            model = data.get('model', 'eleven_flash_v2_5')
            preset = data.get('preset', 'default')
            persona_id = data.get('persona_id', None)
            pretext_id = data.get('pretext_id', None)
            
            if not text:
                return jsonify({"error": "Text is required"}), 400
            
            # Get voice settings from preset
            voice_settings = VOICE_PRESETS.get(preset, VOICE_PRESETS['default'])
            
            # Apply persona settings if selected
            if persona_id:
                voice_settings, persona_voice_id = persona_service.apply_persona_voice_settings(
                    persona_id, voice_settings
                )
                if persona_voice_id:
                    voice_id = persona_voice_id
                
                # Preprocess text for persona-specific vocal cues
                text = persona_service.preprocess_text_for_persona(text, persona_id)
                
                # Add voice prompt prefix for additional guidance
                voice_prompt = persona_service.get_voice_prompt_prefix(persona_id)
                if voice_prompt:
                    text = voice_prompt + text
            
            # Generate audio
            audio_bytes = tts_service.generate_speech(text, voice_id, model, voice_settings)
            audio_base64 = tts_service.audio_to_base64(audio_bytes)
            
            # Add background noise if requested
            noise_config = data.get('noise_config')
            if noise_config and audio_mixing_service:
                try:
                    audio_base64 = audio_mixing_service.add_background_noise(
                        audio_base64, noise_config
                    )
                except Exception as e:
                    logger.warning(f"Failed to add noise: {e}")
            
            return jsonify({
                "audio": audio_base64,
                "format": "mp3",
                "model": model,
                "voice_id": voice_id,
                "preset": preset,
                "persona_id": persona_id,
                "pretext_id": pretext_id,
                "noise_config": noise_config
            })
            
        except Exception as e:
            logger.error(f"Error generating speech: {e}")
            return jsonify({"error": str(e)}), 500
    
    @api.route('/generate_file', methods=['POST'])
    def generate_speech_file():
        """Generate speech and return as downloadable file."""
        if not tts_service.is_configured():
            return jsonify({"error": "API key not configured"}), 400
        
        try:
            data = request.get_json()
            text = data.get('text', '')
            voice_id = data.get('voice_id', 'EXAVITQu4vr4xnSDxMaL')
            model = data.get('model', 'eleven_flash_v2_5')
            preset = data.get('preset', 'default')
            persona_id = data.get('persona_id', None)
            
            if not text:
                return jsonify({"error": "Text is required"}), 400
            
            # Get voice settings from preset
            voice_settings = VOICE_PRESETS.get(preset, VOICE_PRESETS['default'])
            
            # Apply persona settings if selected
            if persona_id:
                voice_settings, persona_voice_id = persona_service.apply_persona_voice_settings(
                    persona_id, voice_settings
                )
                if persona_voice_id:
                    voice_id = persona_voice_id
                
                # Preprocess text for persona-specific vocal cues
                text = persona_service.preprocess_text_for_persona(text, persona_id)
                
                # Add voice prompt prefix for additional guidance
                voice_prompt = persona_service.get_voice_prompt_prefix(persona_id)
                if voice_prompt:
                    text = voice_prompt + text
            
            # Generate audio file
            filename_prefix = f'tts_output_{model}'
            if persona_id:
                filename_prefix += f'_{persona_id}'
                
            tmp_file_path = tts_service.generate_speech_file(
                text, voice_id, model, voice_settings, filename_prefix
            )
            
            # Return the file
            return send_file(
                tmp_file_path,
                mimetype='audio/mpeg',
                as_attachment=True,
                download_name=f'{filename_prefix}.mp3'
            )
            
        except Exception as e:
            logger.error(f"Error generating speech file: {e}")
            return jsonify({"error": str(e)}), 500
    
    @api.route('/generate_pretext_script', methods=['POST'])
    def generate_pretext_script():
        """Generate a sample script based on a pretext."""
        try:
            data = request.get_json()
            pretext_id = data.get('pretext_id')
            
            if not pretext_id:
                return jsonify({"error": "Pretext ID is required"}), 400
            
            result = persona_service.generate_pretext_script(pretext_id)
            return jsonify(result)
            
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Error generating pretext script: {e}")
            return jsonify({"error": str(e)}), 500
    
    @api.route('/test_streaming', methods=['POST'])
    def test_streaming():
        """Test streaming capabilities."""
        if not tts_service.is_configured():
            return jsonify({"error": "API key not configured"}), 400
        
        try:
            data = request.get_json()
            text = data.get('text', 'Hello, this is a streaming test.')
            voice_id = data.get('voice_id', 'EXAVITQu4vr4xnSDxMaL')
            
            # For now, return a simple response
            # In a production app, you'd implement WebSocket streaming
            return jsonify({
                "message": "Streaming endpoint - WebSocket implementation needed",
                "text": text,
                "voice_id": voice_id
            })
            
        except Exception as e:
            logger.error(f"Error in streaming test: {e}")
            return jsonify({"error": str(e)}), 500
    
    # Voice cloning endpoints
    if voice_clone_service:
        @api.route('/voice_samples', methods=['GET'])
        def get_voice_samples():
            """Get list of uploaded voice samples."""
            try:
                samples = voice_clone_service.get_voice_samples()
                return jsonify({"samples": samples})
            except Exception as e:
                logger.error(f"Error fetching voice samples: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/voice_samples/upload', methods=['POST'])
        def upload_voice_sample():
            """Upload a voice sample for cloning."""
            try:
                if 'file' not in request.files:
                    return jsonify({"error": "No file provided"}), 400
                
                file = request.files['file']
                if file.filename == '':
                    return jsonify({"error": "No file selected"}), 400
                
                if not voice_clone_service.allowed_file(file.filename):
                    return jsonify({"error": "Invalid file type. Allowed: wav, mp3, m4a, ogg, flac"}), 400
                
                # Check file size
                file.seek(0, os.SEEK_END)
                file_size = file.tell()
                file.seek(0)
                
                if not voice_clone_service.validate_file_size(file_size):
                    return jsonify({"error": "File too large. Maximum size: 10MB"}), 400
                
                # Save the file
                filepath = voice_clone_service.save_voice_sample(file, file.filename)
                
                return jsonify({
                    "status": "success",
                    "filename": os.path.basename(filepath),
                    "message": "Voice sample uploaded successfully"
                })
                
            except Exception as e:
                logger.error(f"Error uploading voice sample: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/voice_samples/<filename>', methods=['DELETE'])
        def delete_voice_sample(filename):
            """Delete a voice sample."""
            try:
                if voice_clone_service.delete_voice_sample(filename):
                    return jsonify({
                        "status": "success",
                        "message": f"Voice sample '{filename}' deleted"
                    })
                else:
                    return jsonify({"error": "File not found"}), 404
                    
            except Exception as e:
                logger.error(f"Error deleting voice sample: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/clone_voice', methods=['POST'])
        def clone_voice():
            """Clone a voice using uploaded samples."""
            if not tts_service.is_configured():
                return jsonify({"error": "API key not configured"}), 400
            
            try:
                data = request.get_json()
                name = data.get('name', '')
                voice_files = data.get('voice_files', [])
                description = data.get('description', '')
                clone_type = data.get('clone_type', 'instant')  # instant or professional
                
                if not name:
                    return jsonify({"error": "Voice name is required"}), 400
                
                if not voice_files:
                    return jsonify({"error": "At least one voice file is required"}), 400
                
                # Convert filenames to full paths
                full_paths = []
                for filename in voice_files:
                    filepath = os.path.join(voice_clone_service.voices_dir, 
                                          secure_filename(filename))
                    if os.path.exists(filepath):
                        full_paths.append(filepath)
                    else:
                        return jsonify({"error": f"Voice file not found: {filename}"}), 404
                
                # Clone the voice
                if clone_type == 'professional' and len(full_paths) >= 3:
                    result = voice_clone_service.professional_clone_voice(
                        name=name,
                        voice_files=full_paths,
                        description=description
                    )
                else:
                    result = voice_clone_service.instant_clone_voice(
                        name=name,
                        voice_file=full_paths[0],
                        description=description
                    )
                
                return jsonify(result)
                
            except Exception as e:
                logger.error(f"Error cloning voice: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/cloned_voices', methods=['GET'])
        def get_cloned_voices():
            """Get list of cloned voices."""
            if not tts_service.is_configured():
                return jsonify({"error": "API key not configured"}), 400
            
            try:
                voices = voice_clone_service.get_cloned_voices()
                return jsonify({"voices": voices})
            except Exception as e:
                logger.error(f"Error fetching cloned voices: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/cloned_voices/<voice_id>', methods=['DELETE'])
        def delete_cloned_voice(voice_id):
            """Delete a cloned voice."""
            if not tts_service.is_configured():
                return jsonify({"error": "API key not configured"}), 400
            
            try:
                result = voice_clone_service.delete_cloned_voice(voice_id)
                return jsonify(result)
            except Exception as e:
                logger.error(f"Error deleting cloned voice: {e}")
                return jsonify({"error": str(e)}), 500
    
    # Recording endpoints
    if recordings_service:
        @api.route('/recordings', methods=['GET'])
        def get_recordings():
            """Get list of recordings."""
            try:
                limit = request.args.get('limit', type=int)
                recordings = recordings_service.get_recordings(limit=limit)
                return jsonify({"recordings": recordings})
            except Exception as e:
                logger.error(f"Error fetching recordings: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings/<recording_id>', methods=['GET'])
        def get_recording(recording_id):
            """Get specific recording metadata."""
            try:
                recording = recordings_service.get_recording(recording_id)
                if not recording:
                    return jsonify({"error": "Recording not found"}), 404
                return jsonify({"recording": recording})
            except Exception as e:
                logger.error(f"Error fetching recording: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings/<recording_id>/audio', methods=['GET'])
        def get_recording_audio(recording_id):
            """Download recording audio file."""
            try:
                audio_data = recordings_service.get_recording_audio(recording_id)
                if not audio_data:
                    return jsonify({"error": "Recording not found"}), 404
                
                metadata = recordings_service.get_recording(recording_id)
                filename = metadata.get('filename', f'{recording_id}.mp3')
                
                return send_file(
                    io.BytesIO(audio_data),
                    mimetype='audio/mpeg',
                    as_attachment=True,
                    download_name=filename
                )
            except Exception as e:
                logger.error(f"Error downloading recording: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings', methods=['POST'])
        def save_recording():
            """Save a new recording."""
            try:
                data = request.get_json()
                
                required_fields = ['audio', 'text', 'voice_id', 'model']
                for field in required_fields:
                    if field not in data:
                        return jsonify({"error": f"Missing required field: {field}"}), 400
                
                result = recordings_service.save_recording(
                    audio_base64=data['audio'],
                    text=data['text'],
                    voice_id=data['voice_id'],
                    model=data['model'],
                    persona_id=data.get('persona_id'),
                    pretext_id=data.get('pretext_id'),
                    voice_name=data.get('voice_name'),
                    persona_name=data.get('persona_name')
                )
                
                return jsonify(result)
            except Exception as e:
                logger.error(f"Error saving recording: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings/<recording_id>', methods=['DELETE'])
        def delete_recording(recording_id):
            """Delete a recording."""
            try:
                if recordings_service.delete_recording(recording_id):
                    return jsonify({"status": "success", "message": "Recording deleted"})
                else:
                    return jsonify({"error": "Recording not found"}), 404
            except Exception as e:
                logger.error(f"Error deleting recording: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings/statistics', methods=['GET'])
        def get_recording_statistics():
            """Get recording statistics."""
            try:
                stats = recordings_service.get_statistics()
                return jsonify({"statistics": stats})
            except Exception as e:
                logger.error(f"Error fetching statistics: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/recordings/search', methods=['GET'])
        def search_recordings():
            """Search recordings by text."""
            try:
                query = request.args.get('q', '')
                if not query:
                    return jsonify({"error": "Query parameter 'q' is required"}), 400
                
                results = recordings_service.search_recordings(query)
                return jsonify({"recordings": results})
            except Exception as e:
                logger.error(f"Error searching recordings: {e}")
                return jsonify({"error": str(e)}), 500
    
    # Audio mixing endpoints
    if audio_mixing_service:
        @api.route('/noise_types', methods=['GET'])
        def get_noise_types():
            """Get available noise types."""
            try:
                types = audio_mixing_service.get_noise_types()
                return jsonify({"noise_types": types})
            except Exception as e:
                logger.error(f"Error fetching noise types: {e}")
                return jsonify({"error": str(e)}), 500
        
        @api.route('/noise_profiles', methods=['GET'])
        def get_noise_profiles():
            """Get predefined noise profiles."""
            profiles = {}
            for scenario in ['office', 'phone', 'quiet', 'busy']:
                profile = audio_mixing_service.create_noise_profile(scenario)
                profiles[scenario] = {
                    'description': profile.get('description', ''),
                    'config': {k: v for k, v in profile.items() if k != 'description'}
                }
            return jsonify({"profiles": profiles})
    
    return api