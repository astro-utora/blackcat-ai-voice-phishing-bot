"""Data retrieval endpoints."""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import Dict, List, Any
from pydantic import BaseModel
from loguru import logger

from app.core import state
from app.services.core.data_loader import DataLoaderService

router = APIRouter()


# Pydantic Models
class PhoneNumberRecord(BaseModel):
    phone_number: str
    persona: str
    ivr_digits: str
    lags: str


class PhoneNumberListResponse(BaseModel):
    phone_numbers: List[PhoneNumberRecord]
    total_count: int


class SpoofNumberRecord(BaseModel):
    spoof_number: str


class SpoofNumberListResponse(BaseModel):
    spoof_numbers: List[SpoofNumberRecord]
    total_count: int


class PersonaRecord(BaseModel):
    id: str
    name: str
    avatar_id: str


class PersonaListResponse(BaseModel):
    personas: List[PersonaRecord]
    total_count: int


class PretextRecord(BaseModel):
    id: str
    objective: str


class PretextListResponse(BaseModel):
    pretexts: List[PretextRecord]
    total_count: int


class SampleCallRecord(BaseModel):
    persona: str
    phone_number: str
    ivr_digits: str
    lags: str
    avatar_id: str
    default_pretext: str


class SampleCallListResponse(BaseModel):
    samples: List[SampleCallRecord]
    total_count: int


# Additional Models
class DataLoaderStatusResponse(BaseModel):
    service_running: bool
    data_dir: str
    data_files_status: Dict[str, Dict[str, Any]]
    total_records: Dict[str, int]


# Dependency
def get_data_loader() -> DataLoaderService:
    """Get data loader service from state."""
    data_loader = state.get_data_loader()
    if not data_loader:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data loader service not available"
        )
    return data_loader


@router.get("/phone-numbers", response_model=PhoneNumberListResponse)
async def get_phone_numbers(data_loader: DataLoaderService = Depends(get_data_loader)):
    """Get all phone numbers."""
    try:
        phone_numbers_data = data_loader.phone_numbers
        
        # Transform data to match our model
        phone_records = []
        for i, record in enumerate(phone_numbers_data):
            phone_records.append(PhoneNumberRecord(
                phone_number=str(record.get('phone_number', record.get('Phone Number', ''))),
                persona=str(record.get('persona', record.get('Persona', ''))),
                ivr_digits=str(record.get('ivr_digits', record.get('IVR Digits', ''))),
                lags=str(record.get('lags', record.get('Lags', '')))
            ))
        
        # Log warning if no data is available
        if not phone_records:
            logger.warning("No phone number data available - check if files exist and are properly formatted")
        
        logger.info(f"Retrieved {len(phone_records)} phone numbers")
        return PhoneNumberListResponse(
            phone_numbers=phone_records,
            total_count=len(phone_records)
        )
    except Exception as e:
        logger.error(f"Error retrieving phone numbers: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving phone numbers"
        )


@router.get("/spoof-numbers", response_model=SpoofNumberListResponse)
async def get_spoof_numbers(data_loader: DataLoaderService = Depends(get_data_loader)):
    """Get all spoofed numbers."""
    try:
        spoof_numbers_data = data_loader.spoof_numbers
        
        # Transform data to match our model
        spoof_records = []
        for i, spoof_number in enumerate(spoof_numbers_data):
            spoof_records.append(SpoofNumberRecord(
                spoof_number=str(spoof_number)
            ))
        
        # Log warning if no data is available
        if not spoof_records:
            logger.warning("No spoof number data available - check if files exist and are properly formatted")
        
        logger.info(f"Retrieved {len(spoof_records)} spoof numbers")
        return SpoofNumberListResponse(
            spoof_numbers=spoof_records,
            total_count=len(spoof_records)
        )
    except Exception as e:
        logger.error(f"Error retrieving spoof numbers: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving spoof numbers"
        )


@router.get("/personas", response_model=PersonaListResponse)
async def get_personas(data_loader: DataLoaderService = Depends(get_data_loader)):
    """Get all personas."""
    try:
        personas_data = data_loader.personas
        
        # Transform data to match our model
        persona_records = []
        for persona_id, persona_data in personas_data.items():
            persona_records.append(PersonaRecord(
                id=persona_id,
                name=str(persona_data.get('name', '')),
                avatar_id=str(persona_data.get('avatar_id', ''))
            ))
        
        # Log warning if no data is available
        if not persona_records:
            logger.warning("No persona data available - check if files exist and are properly formatted")
        
        logger.info(f"Retrieved {len(persona_records)} personas")
        return PersonaListResponse(
            personas=persona_records,
            total_count=len(persona_records)
        )
    except Exception as e:
        logger.error(f"Error retrieving personas: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving personas"
        )


@router.get("/pretexts", response_model=PretextListResponse)
async def get_pretexts(data_loader: DataLoaderService = Depends(get_data_loader)):
    """Get all pretexts."""
    try:
        pretexts_data = data_loader.pretexts
        
        # Transform data to match our model
        pretext_records = []
        for pretext_id, pretext_data in pretexts_data.items():
            pretext_records.append(PretextRecord(
                id=pretext_id,
                objective=str(pretext_data.get('objective', ''))
            ))
        
        # Log warning if no data is available
        if not pretext_records:
            logger.warning("No pretext data available - check if files exist and are properly formatted")
        
        logger.info(f"Retrieved {len(pretext_records)} pretexts")
        return PretextListResponse(
            pretexts=pretext_records,
            total_count=len(pretext_records)
        )
    except Exception as e:
        logger.error(f"Error retrieving pretexts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving pretexts"
        )


@router.get("/call/samples", response_model=SampleCallListResponse)
async def get_call_samples(data_loader: DataLoaderService = Depends(get_data_loader)):
    """Get all sample call records with persona, phone number, IVR digits, lags, avatar_id, and default_pretext."""
    try:
        phone_numbers_data = data_loader.phone_numbers
        personas_data = data_loader.personas
        
        sample_records = []
        for record in phone_numbers_data:
            persona = str(record.get('Persona', ''))
            phone_number = str(record.get('Phone Number', ''))
            ivr_digits = str(record.get('IVR Digits', ''))
            lags = str(record.get('Lags', ''))
            
            # Get additional fields from personas.yaml based on persona
            persona_data = personas_data.get(persona, {})
            avatar_id = str(persona_data.get('avatar_id', ''))
            default_pretext = str(persona_data.get('default_pretext', ''))
            
            sample_records.append(SampleCallRecord(
                persona=persona,
                phone_number=phone_number,
                ivr_digits=ivr_digits,
                lags=lags,
                avatar_id=avatar_id,
                default_pretext=default_pretext
            ))
        
        # Log warning if no data is available
        if not sample_records:
            logger.warning("No sample call data available - check if files exist and are properly formatted")
        
        logger.info(f"Retrieved {len(sample_records)} sample call records")
        return SampleCallListResponse(
            samples=sample_records,
            total_count=len(sample_records)
        )
    except Exception as e:
        logger.error(f"Error retrieving sample call records: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving sample call records"
        )