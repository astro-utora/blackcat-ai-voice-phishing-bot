# Call Flows Module

This module contains the conversation flow logic for different personas, separated from the persona character definitions.

## Structure

- **`base_flow.py`** - Base class for all call flows
- **`compliance_representative_flow.py`** - Call flow for the Compliance Representative persona
- **`it_liason_flow.py`** - Call flow for the IT Liaison persona

## Purpose

The callflows module separates the conversation logic (states, prompts, objectives) from the persona implementation. This allows for:

1. **Clear separation of concerns** - Flow logic vs. character behavior
2. **Reusability** - Multiple personas could potentially use the same flow
3. **Maintainability** - Easier to update prompts and objectives without touching persona logic
4. **Testing** - Can test flows independently from persona behavior

## Usage

Personas import and use callflows like this:

```python
from ..callflows import ComplianceRepresentativeFlow

class ComplianceRepresentativePersona(BasePersona):
    def __init__(self):
        self.call_flow = ComplianceRepresentativeFlow()
        # ... rest of initialization
    
    def get_stage_prompt(self, state):
        return self.call_flow.get_prompt(state)
```

## Adding New Call Flows

1. Create a new file in `callflows/` (e.g., `new_persona_flow.py`)
2. Extend `BaseCallFlow` and implement required methods:
   - `_define_stages()` - Define all conversation stages
   - `_define_core_flow()` - Define the main flow sequence
   - `_define_reserve_flow()` - Define backup questions
   - `_define_fallbacks()` - Define fallback responses
3. Add the new flow to `__init__.py`
4. Update the corresponding persona to use the new flow