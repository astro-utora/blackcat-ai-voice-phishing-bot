"""Data loader service for hot-reloading configuration files."""

import asyncio
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml
import pandas as pd
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent
from loguru import logger

from app.core.config import settings


class ConfigFileHandler(FileSystemEventHandler):
    """Handles file system events for configuration files."""
    
    def __init__(self, data_loader: 'DataLoaderService'):
        self.data_loader = data_loader
        
    def on_modified(self, event: FileSystemEvent):
        """Handle file modification events."""
        if not event.is_directory:
            asyncio.create_task(self.data_loader.reload_file(event.src_path))
    
    def on_created(self, event: FileSystemEvent):
        """Handle file creation events."""
        if not event.is_directory:
            asyncio.create_task(self.data_loader.reload_file(event.src_path))


class DataLoaderService:
    """Service for loading and hot-reloading configuration data."""
    
    def __init__(self, data_dir: Path):
        """Initialize data loader service."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Data storage
        self.personas: Dict[str, Dict] = {}
        self.pretexts: Dict[str, Dict] = {}
        self.phone_numbers: List[Dict] = []
        self.spoof_numbers: List[str] = []
        self.pii_keywords: List[str] = []
        self.fear_phrases: List[str] = []
        self.voice_files: Dict[str, str] = {}  # Maps voice_id to file path
        self.voice_mappings: Dict[str, Dict] = {}  # Maps voice IDs to personas
        self.acronyms: Dict[str, Any] = {}  # Acronym configurations
        
        # File watcher
        self.observer: Optional[Observer] = None
        self._running = False
        
        logger.info(f"DataLoaderService initialized with data_dir: {self.data_dir}")
    
    async def start(self):
        """Start the data loader service."""
        logger.info("Starting DataLoaderService...")
        
        # Load all initial data
        await self.load_all_data()
        
        # Start file watcher
        self._start_file_watcher()
        
        self._running = True
        logger.info("DataLoaderService started")
    
    async def stop(self):
        """Stop the data loader service."""
        logger.info("Stopping DataLoaderService...")
        
        self._running = False
        
        # Stop file watcher
        if self.observer and self.observer.is_alive():
            self.observer.stop()
            self.observer.join()
        
        logger.info("DataLoaderService stopped")
    
    def _start_file_watcher(self):
        """Start watching for file changes."""
        self.observer = Observer()
        handler = ConfigFileHandler(self)
        self.observer.schedule(handler, str(self.data_dir), recursive=False)
        self.observer.start()
        logger.info("File watcher started")
    
    async def load_all_data(self):
        """Load all configuration data."""
        tasks = [
            self.load_personas(),
            self.load_pretexts(),
            self.load_phone_numbers(),
            self.load_spoof_numbers(),
            self.load_pii_keywords(),
            self.load_fear_phrases(),
            self.load_voice_files(),  # Add voice file loading
            self.load_voice_mappings(),  # Add voice mappings loading
            self.load_acronyms(),  # Add acronyms loading
        ]
        
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("All configuration data loaded")
    
    async def reload_file(self, file_path: str):
        """Reload a specific file."""
        file_path = Path(file_path)
        file_name = file_path.name
        
        logger.info(f"Reloading file: {file_name}")
        
        try:
            if file_name == settings.personas_file:
                await self.load_personas()
            elif file_name == settings.pretexts_file:
                await self.load_pretexts()
            elif file_name == settings.phone_numbers_file:
                await self.load_phone_numbers()
            elif file_name == settings.spoof_numbers_file:
                await self.load_spoof_numbers()
            elif file_name == settings.pii_keywords_file:
                await self.load_pii_keywords()
            elif file_name == settings.fear_phrases_file:
                await self.load_fear_phrases()
            elif file_name == "voice_mappings.yaml":
                await self.load_voice_mappings()
            elif file_name == "acronyms.yaml":
                await self.load_acronyms()
            else:
                logger.warning(f"Unknown configuration file: {file_name}")
        except Exception as e:
            logger.error(f"Error reloading file {file_name}: {e}")
    
    async def load_personas(self):
        """Load personas from YAML file."""
        file_path = self.data_dir / settings.personas_file
        
        if not file_path.exists():
            logger.warning(f"Personas file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            self.personas = data.get('personas', {})
            logger.info(f"Loaded {len(self.personas)} personas")
            
        except Exception as e:
            logger.error(f"Error loading personas: {e}")
    
    async def load_pretexts(self):
        """Load pretexts from YAML file."""
        file_path = self.data_dir / settings.pretexts_file
        
        if not file_path.exists():
            logger.warning(f"Pretexts file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            self.pretexts = data.get('pretexts', {})
            logger.info(f"Loaded {len(self.pretexts)} pretexts")
            
        except Exception as e:
            logger.error(f"Error loading pretexts: {e}")
    
    async def load_phone_numbers(self):
        """Load phone numbers from Excel file."""
        file_path = self.data_dir / settings.phone_numbers_file
        
        if not file_path.exists():
            logger.warning(f"Phone numbers file not found: {file_path}")
            return
        
        try:
            df = pd.read_excel(file_path)
            self.phone_numbers = df.to_dict('records')
            logger.info(f"Loaded {len(self.phone_numbers)} phone numbers")
            
        except Exception as e:
            logger.error(f"Error loading phone numbers: {e}")
    
    async def load_spoof_numbers(self):
        """Load spoof numbers from Excel file."""
        file_path = self.data_dir / settings.spoof_numbers_file
        
        if not file_path.exists():
            logger.warning(f"Spoof numbers file not found: {file_path}")
            return
        
        try:
            df = pd.read_excel(file_path)
            # Assuming first column contains the numbers
            self.spoof_numbers = df.iloc[:, 0].tolist()
            logger.info(f"Loaded {len(self.spoof_numbers)} spoof numbers")
            
        except Exception as e:
            logger.error(f"Error loading spoof numbers: {e}")
    
    async def load_pii_keywords(self):
        """Load PII keywords from text file."""
        file_path = self.data_dir / settings.pii_keywords_file
        
        if not file_path.exists():
            logger.warning(f"PII keywords file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                self.pii_keywords = [line.strip() for line in f if line.strip()]
            
            logger.info(f"Loaded {len(self.pii_keywords)} PII keywords")
            
        except Exception as e:
            logger.error(f"Error loading PII keywords: {e}")
    
    async def load_fear_phrases(self):
        """Load fear phrases from text file."""
        file_path = self.data_dir / settings.fear_phrases_file
        
        if not file_path.exists():
            logger.warning(f"Fear phrases file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                self.fear_phrases = [line.strip() for line in f if line.strip()]
            
            logger.info(f"Loaded {len(self.fear_phrases)} fear phrases")
            
        except Exception as e:
            logger.error(f"Error loading fear phrases: {e}")
    
    async def load_voice_files(self):
        """Load voice files from the voices subdirectory."""
        voices_dir = self.data_dir / "voices"
        
        if not voices_dir.exists():
            logger.info(f"Creating voices directory: {voices_dir}")
            voices_dir.mkdir(exist_ok=True)
            return
        
        try:
            self.voice_files = {}
            
            # Look for .wav files in the voices directory
            for voice_file in voices_dir.glob("*.wav"):
                voice_id = voice_file.stem  # filename without extension
                self.voice_files[voice_id] = str(voice_file.absolute())
                logger.info(f"Loaded voice file: {voice_id} -> {voice_file.name}")
            
            logger.info(f"Loaded {len(self.voice_files)} voice files")
            
        except Exception as e:
            logger.error(f"Error loading voice files: {e}")
    
    def get_persona(self, persona_id: str) -> Optional[Dict]:
        """Get a specific persona by ID."""
        persona = self.personas.get(persona_id)
        if persona and isinstance(persona, dict):
            # Ensure the persona has an 'id' field
            persona = persona.copy()  # Create a copy to avoid modifying the original
            persona['id'] = persona_id
        return persona
    
    def get_pretext(self, pretext_id: str) -> Optional[Dict]:
        """Get a specific pretext by ID."""
        return self.pretexts.get(pretext_id)
    
    def get_random_phone_number(self) -> Optional[Dict]:
        """Get a random phone number from the list."""
        if not self.phone_numbers:
            return None
        
        import random
        return random.choice(self.phone_numbers)
    
    def get_random_spoof_number(self) -> Optional[str]:
        """Get a random spoof number from the list."""
        if not self.spoof_numbers:
            return None
        
        import random
        return random.choice(self.spoof_numbers)
    
    def is_pii_keyword(self, text: str) -> bool:
        """Check if text contains PII keywords."""
        text_lower = text.lower()
        return any(keyword.lower() in text_lower for keyword in self.pii_keywords)
    
    def is_fear_phrase(self, text: str) -> bool:
        """Check if text contains fear phrases."""
        text_lower = text.lower()
        return any(phrase.lower() in text_lower for phrase in self.fear_phrases)
    
    def get_voice_file(self, voice_id: str) -> Optional[str]:
        """Get voice file path by ID."""
        return self.voice_files.get(voice_id)
    
    def get_persona_voice(self, persona_id: str) -> Optional[str]:
        """Get voice file for a persona."""
        persona = self.personas.get(persona_id, {})
        voice_id = persona.get("voice_id")
        
        if voice_id:
            return self.get_voice_file(voice_id)
        return None
    
    async def load_voice_mappings(self):
        """Load voice mappings from YAML file."""
        file_path = self.data_dir / "voice_mappings.yaml"
        
        if not file_path.exists():
            logger.warning(f"Voice mappings file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            self.voice_mappings = data.get('voice_mappings', {})
            logger.info(f"Loaded {len(self.voice_mappings)} voice mappings")
            
        except Exception as e:
            logger.error(f"Error loading voice mappings: {e}")
    
    async def load_acronyms(self):
        """Load acronyms from YAML file."""
        file_path = self.data_dir / "acronyms.yaml"
        
        if not file_path.exists():
            logger.warning(f"Acronyms file not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            
            self.acronyms = data
            acronym_count = len(data.get('acronyms', {}))
            logger.info(f"Loaded {acronym_count} acronyms")
            
        except Exception as e:
            logger.error(f"Error loading acronyms: {e}")
    
    def get_all_data(self) -> Dict[str, Any]:
        """Get all loaded data."""
        return {
            "personas": self.personas,
            "pretexts": self.pretexts,
            "phone_numbers_count": len(self.phone_numbers),
            "spoof_numbers_count": len(self.spoof_numbers),
            "pii_keywords_count": len(self.pii_keywords),
            "fear_phrases_count": len(self.fear_phrases),
            "voice_mappings": self.voice_mappings,
            "acronyms_count": len(self.acronyms.get('acronyms', {})),
        } 