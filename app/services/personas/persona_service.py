"""Persona and pretext management service."""
import logging
import re
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

class PersonaService:
    """Service for handling personas and pretexts."""
    
    def __init__(self, personas: Dict, pretexts: Dict, voice_mappings: Dict = None, acronyms: Dict = None):
        self.personas = personas
        self.pretexts = pretexts
        self.voice_mappings = voice_mappings or {}
        self.acronyms = acronyms or {}
        
        # Log loaded personas for debugging
        logger.info(f"PersonaService initialized with {len(self.personas)} personas")
        for persona_id, persona_data in self.personas.items():
            voice_id = persona_data.get('voice_id', 'NOT SET')
            logger.info(f"  - {persona_id}: voice_id={voice_id}")
        
        # Precompile regex patterns for acronym detection
        self._compile_acronym_patterns()
    
    def get_personas_list(self) -> List[Dict]:
        """Get formatted list of all personas."""
        personas_list = []
        for persona_id, persona_data in self.personas.items():
            personas_list.append({
                "id": persona_id,
                "name": persona_data.get('name', 'Unknown'),
                "description": persona_data.get('description', ''),
                "voice_id": persona_data.get('voice_id', None),
                "default_pretext": persona_data.get('default_pretext', None),
                "voice_characteristics": persona_data.get('voice_characteristics', {}),
                "background": persona_data.get('background', {}),
                "personality_traits": persona_data.get('personality_traits', []),
                "conversation_style": persona_data.get('conversation_style', [])
            })
        return personas_list
    
    def get_pretexts_list(self) -> List[Dict]:
        """Get formatted list of all pretexts."""
        pretexts_list = []
        for pretext_id, pretext_data in self.pretexts.items():
            pretexts_list.append({
                "id": pretext_id,
                "objective": pretext_data.get('objective', ''),
                "approach": pretext_data.get('approach', ''),
                "persona": pretext_data.get('persona', 'default'),
                "key_points": pretext_data.get('key_points', []),
                "conversation_flow": pretext_data.get('conversation_flow', {}),
                "target_contacts": pretext_data.get('target_contacts', []),
                "constraints": pretext_data.get('constraints', [])
            })
        return pretexts_list
    
    def get_persona(self, persona_id: str) -> Optional[Dict]:
        """Get specific persona by ID."""
        return self.personas.get(persona_id)
    
    def get_pretext(self, pretext_id: str) -> Optional[Dict]:
        """Get specific pretext by ID."""
        return self.pretexts.get(pretext_id)
    
    def apply_persona_voice_settings(self, persona_id: str, base_settings: Dict) -> Tuple[Dict, Optional[str]]:
        """Apply persona-specific voice settings and return modified settings and voice_id."""
        logger.info(f"apply_persona_voice_settings called with persona_id: {persona_id}")
        logger.info(f"Available personas: {list(self.personas.keys())}")
        
        # Try to find persona with exact match first
        persona = None
        if persona_id in self.personas:
            persona = self.personas[persona_id]
            logger.info(f"Found exact match for persona '{persona_id}'")
        else:
            # Try to find persona with partial match
            for key in self.personas.keys():
                if persona_id.startswith(key) or key.startswith(persona_id):
                    persona = self.personas[key]
                    logger.info(f"Using persona '{key}' for requested persona_id '{persona_id}'")
                    break
        
        # If still no persona found, use defaults based on known persona types
        if not persona:
            logger.info(f"Persona '{persona_id}' not found in personas dict, using defaults")
            persona = {}  # Empty dict to prevent AttributeError
        
        voice_settings = base_settings.copy()
        voice_id = None
        
        # Use persona's voice if available
        if persona and 'voice_id' in persona and persona['voice_id']:
            logger.info(f"Persona has voice_id field: {persona['voice_id']}")
            # Check if it's a custom voice or ElevenLabs voice
            custom_voices = ['sarah_voice', 'emily_voice', 'jeremy_voice', 
                           'marta_voice', 'alex_voice', 'michael_voice']
            if persona['voice_id'] not in custom_voices:
                voice_id = persona['voice_id']
                logger.info(f"Found voice_id '{voice_id}' in persona '{persona_id}'")
            else:
                logger.info(f"Persona {persona_id} uses custom voice {persona['voice_id']}, using default voice instead")
        else:
            logger.info(f"Persona does not have voice_id or voice_id is empty: persona={bool(persona)}, has_voice_id={'voice_id' in persona if persona else False}")
        
        # If no voice_id from persona, check default mappings
        if not voice_id:
            # Assign default ElevenLabs voices to personas - ONLY 4 official persona IDs
            default_voice_mapping = {
                'sarah_compliance': 'i7vPmJ2yNcoEVAdpHcQa',  
                'emily_it': 'aUNOP2y8xEvi4nZebjIw',          
                'jeremy_security': 's0XGIcqmceN2l7kjsqoZ',  
                'marta_infosec': 'uYXf8XasLslADfZ2MB4u'      
            }
            
            if persona_id in default_voice_mapping:
                voice_id = default_voice_mapping[persona_id]
                logger.info(f"Using default voice {voice_id} for persona {persona_id}")
        
        # Adjust voice settings based on persona characteristics
        voice_chars = persona.get('voice_characteristics', {})
        pace = voice_chars.get('pace', '')
        tone = voice_chars.get('tone', '')
        modulation = voice_chars.get('modulation', '')
        
        # Persona-specific voice settings based on the report
        # ONLY use the 4 official persona IDs
        if persona_id == 'sarah_compliance':
            # Sarah: Slightly fast, calm professional, structured
            voice_settings['stability'] = 0.75  # High stability for professional consistency
            voice_settings['similarity_boost'] = 0.85  # High similarity for authority
            voice_settings['style'] = 0.2  # Low style for calm professionalism
            voice_settings['use_speaker_boost'] = True  # Clear articulation
            logger.info(f"Applied Sarah voice settings for persona: {persona_id}")
            
        elif persona_id == 'emily_it':
            # Emily: Brisk but controlled, upbeat, pitch variation
            voice_settings['stability'] = 0.4  # Lower stability for more variation
            voice_settings['similarity_boost'] = 0.7  # Moderate similarity for warmth
            voice_settings['style'] = 0.6  # Higher style for upbeat energy
            voice_settings['use_speaker_boost'] = True  # Clear tech explanations
            logger.info(f"Applied Emily voice settings for persona: {persona_id}")
            
        elif persona_id == 'jeremy_security':
            # Jeremy: Even and methodical, calm composed, low-mid resonance
            voice_settings['stability'] = 0.85  # Very high stability for methodical delivery
            voice_settings['similarity_boost'] = 0.9  # Very high similarity for authority
            voice_settings['style'] = 0.1  # Very low style for matter-of-fact tone
            voice_settings['use_speaker_boost'] = True  # Professional clarity
            logger.info(f"Applied Jeremy voice settings for persona: {persona_id}")
            
        elif persona_id == 'marta_infosec':
            # Marta: Slightly quick, inquisitive, gentle rises
            voice_settings['stability'] = 0.5  # Moderate stability for natural variation
            voice_settings['similarity_boost'] = 0.65  # Lower similarity for junior tone
            voice_settings['style'] = 0.4  # Moderate style for inquisitive nature
            voice_settings['use_speaker_boost'] = True  # Clear but softer
            logger.info(f"Applied Marta voice settings for persona: {persona_id}")
        else:
            logger.warning(f"No specific voice settings for persona: {persona_id}, using defaults")
        
        logger.info(f"Returning from apply_persona_voice_settings: voice_id={voice_id}")
        return voice_settings, voice_id
    
    def _compile_acronym_patterns(self):
        """Compile regex patterns for acronym detection."""
        self.acronym_patterns = {}
        if 'acronyms' in self.acronyms:
            for acronym, expansion in self.acronyms['acronyms'].items():
                # Create pattern that matches whole word boundaries
                pattern = re.compile(r'\b' + re.escape(acronym) + r'\b', re.IGNORECASE)
                self.acronym_patterns[acronym] = (pattern, expansion)
    
    def _process_acronyms(self, text: str) -> str:
        """Process acronyms in text based on pronunciation rules."""
        if not self.acronyms:
            return text
        
        # Get pronunciation overrides
        pronunciation_overrides = self.acronyms.get('pronunciation_overrides', {})
        spell_out = set(pronunciation_overrides.get('spell_out', []))
        pronounce_as_word = pronunciation_overrides.get('pronounce_as_word', {})
        special = pronunciation_overrides.get('special', {})
        
        # Process each acronym
        for acronym, (pattern, expansion) in self.acronym_patterns.items():
            # Check for special pronunciations first
            if acronym in special:
                replacement = special[acronym]
            # Check if it should be pronounced as a word
            elif acronym in pronounce_as_word:
                replacement = pronounce_as_word[acronym]
            # Check if it should be spelled out
            elif acronym in spell_out:
                # For spell-out, we use the acronym itself with spaces
                replacement = ' '.join(list(acronym))
            # Default: use the full expansion
            else:
                replacement = expansion
            
            # Replace all occurrences while preserving case
            matches = list(pattern.finditer(text))
            for match in reversed(matches):  # Process in reverse to maintain positions
                original = match.group(0)
                # Preserve original case for the replacement
                if original.isupper():
                    text = text[:match.start()] + replacement.upper() + text[match.end():]
                elif original[0].isupper():
                    text = text[:match.start()] + replacement.capitalize() + text[match.end():]
                else:
                    text = text[:match.start()] + replacement.lower() + text[match.end():]
        
        return text
    
    def preprocess_text_for_persona(self, text: str, persona_id: str) -> str:
        """Preprocess text to include vocal cues based on persona characteristics."""
        # First process acronyms
        text = self._process_acronyms(text)
        
        if persona_id not in self.personas:
            return text
        
        persona = self.personas[persona_id]
        voice_chars = persona.get('voice_characteristics', {})
        
        # Apply persona-specific text modifications based on the report
        if persona_id == 'sarah_compliance':
            # Sarah - structured, slightly fast, calm professional
            # Add brief pauses for checklist items
            text = text.replace('. ', '... ')
            # Emphasize key compliance terms
            text = text.replace('compliance', '*compliance*')
            text = text.replace('Medicare', '*Medicare*')
            text = text.replace('Medicaid', '*Medicaid*')
            text = text.replace('requirement', '*requirement*')
            text = text.replace('federal', '*federal*')
            # Key phrases from report
            text = text.replace("Walgreens brought us in", "*Walgreens brought us in*")
            text = text.replace("100% compliant", "*100% compliant*")
            text = text.replace("district manager", "district manager...")
            # Structured checklist pauses
            text = text.replace("Quick question -", "Quick question -...")
            
        elif persona_id == 'emily_it_support':
            # Emily - upbeat, micro-pauses, pitch variation
            # Add micro-pauses after questions
            text = text.replace('?', '?...')
            # Add emphasis for empathetic phrases from report
            text = text.replace('Totally understand', '*Totally understand*...')
            text = text.replace('No problem', '*No problem*')
            text = text.replace("I had to stay home", "I had to stay home...")
            text = text.replace("my little one", "*my little one*")
            # Tech urgency
            text = text.replace("slowness", "*slowness*")
            text = text.replace("3rd party logistics", "*3rd party logistics*")
            # Quick pace with micro-pauses
            text = text.replace(', ', ', ')  # Shorter pauses
            
        elif persona_id == 'jeremy_soc':
            # Jeremy - methodical, low-mid resonance, confirmation phrases
            # Add deliberate pauses between items
            text = text.replace('. ', '.... ')
            # Emphasize confirmation phrases from report
            text = text.replace('Great.', '**Great.**...')
            text = text.replace('Thanks for confirming that', '**Thanks for confirming that**')
            text = text.replace("Security Operations Center", "*Security Operations Center*")
            text = text.replace("spot-checks", "*spot-checks*...")
            # Authority markers
            text = text.replace("SOC", "**SOC**")
            text = text.replace("anonymous", "*anonymous*")
            # Slower, methodical delivery
            text = text.replace('?', '?... ')
            text = text.replace("Can you describe", "Can you describe...")
            
        elif persona_id == 'marta_endpoint':
            # Marta - slightly quick, gentle rises, short phrases
            # Add rises for verification questions from report
            text = text.replace('right?', '*right?*')
            text = text.replace('Just double-checking', '*Just double-checking*...')
            text = text.replace('Still accurate', '*Still accurate*')
            text = text.replace("just take two minutes", "*just take two minutes*")
            text = text.replace("Just confirming", "*Just confirming*...")
            # References to authority
            text = text.replace("Jim", "*Jim*")
            text = text.replace("4W-approved", "*4W-approved*")
            text = text.replace("Monday", "*Monday*")
            # Quick delivery with short pauses
            text = text.replace('. ', '.. ')
            text = text.replace('...', '..')  # Shorten existing pauses
        
        return text
    
    def get_voice_prompt_prefix(self, persona_id: str) -> str:
        """Get a voice instruction prefix based on persona characteristics."""
        if persona_id not in self.personas:
            return ""
        
        persona = self.personas[persona_id]
        voice_chars = persona.get('voice_characteristics', {})
        
        prompts = {
            'sarah_compliance': "[Speaking in a calm, professional tone with slight urgency, maintaining authority while being supportive] ",
            'emily_it_support': "[Speaking with upbeat energy and genuine helpfulness, varying pitch when showing empathy] ",
            'jeremy_soc': "[Speaking with calm authority and methodical pacing, using low-mid resonance] ",
            'marta_endpoint': "[Speaking quickly but respectfully, with gentle rises when asking for confirmation] "
        }
        
        return prompts.get(persona_id, "")
    
    def generate_pretext_script(self, pretext_id: str) -> Dict:
        """Generate a sample script based on a pretext."""
        if pretext_id not in self.pretexts:
            raise ValueError("Invalid pretext ID")
        
        pretext = self.pretexts[pretext_id]
        persona_id = pretext.get('persona', 'default')
        persona = self.personas.get(persona_id, self.personas.get('default', {}))
        
        # Build sample script from conversation flow
        flow = pretext.get('conversation_flow', {})
        script_parts = []
        
        # Introduction
        if 'introduction' in flow:
            script_parts.append(flow['introduction'])
        
        # Add some key points or questions
        if 'authority' in flow:
            script_parts.append(flow['authority'])
        elif 'issue' in flow:
            script_parts.append(flow['issue'])
        elif 'time_awareness' in flow:
            script_parts.append(flow['time_awareness'])
        
        # Add a sample question from checklist/verification
        if 'checklist' in flow and isinstance(flow['checklist'], list) and flow['checklist']:
            script_parts.append(f"Quick question - {flow['checklist'][0]}")
        elif 'verification' in flow and isinstance(flow['verification'], list) and flow['verification']:
            script_parts.append(f"Can you help me verify - {flow['verification'][0]}")
        elif 'confirmations' in flow and isinstance(flow['confirmations'], list) and flow['confirmations']:
            script_parts.append(flow['confirmations'][0])
        
        # Add closing if available
        if 'closing' in flow:
            script_parts.append(flow['closing'])
        
        # Join with appropriate pauses
        full_script = " ... ".join(script_parts)
        
        return {
            "script": full_script,
            "persona_id": persona_id,
            "persona_name": persona.get('name', 'Unknown'),
            "pretext_objective": pretext.get('objective', '')
        }
    
    def get_persona_for_voice(self, voice_id: str) -> Optional[str]:
        """Get persona ID associated with a voice ID."""
        mapping = self.voice_mappings.get(voice_id, {})
        if isinstance(mapping, dict) and 'persona' in mapping:
            return mapping['persona']
        return None
    
    def get_voices_for_persona(self, persona_id: str) -> List[str]:
        """Get all voice IDs associated with a persona."""
        voice_ids = []
        for voice_id, mapping in self.voice_mappings.items():
            if isinstance(mapping, dict) and mapping.get('persona') == persona_id:
                voice_ids.append(voice_id)
        return voice_ids
    
    def get_voice_persona_mappings(self) -> Dict[str, Dict]:
        """Get all voice to persona mappings with details."""
        mappings = {}
        for voice_id, mapping in self.voice_mappings.items():
            if isinstance(mapping, dict) and 'persona' in mapping:
                persona_id = mapping['persona']
                persona = self.personas.get(persona_id)
                if persona:
                    mappings[voice_id] = {
                        'persona_id': persona_id,
                        'persona_name': persona.get('name', 'Unknown'),
                        'persona_description': persona.get('description', '')
                    }
        return mappings