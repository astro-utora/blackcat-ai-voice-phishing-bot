# Personas Directory

This directory contains all persona implementations for the chatbot system. Each persona is automatically discovered and loaded when the application starts.

## Structure

- `framework.py` - Base classes and interfaces for creating personas
- `__init__.py` - Automatic persona discovery and loading system
- `[persona_name].py` - Individual persona implementations

## Creating a New Persona

To add a new persona, follow these steps:

### 1. Create a new Python file

Create a new file in this directory with a descriptive name (e.g., `alex_sales.py`).

### 2. Implement the Conversation Flow

Create a class that extends `ConversationFlow`:

```python
from typing import Dict, Tuple
from .framework import (
    ConversationState, ConversationFlow, PersonaConfig, 
    BasePersona, StageConfig
)

class SalesFlow(ConversationFlow):
    def get_stages(self) -> Dict[ConversationState, StageConfig]:
        # Define your conversation stages
        return {
            ConversationState.OPENING: StageConfig(
                state=ConversationState.OPENING,
                prompt="Your opening prompt here",
                next_states={"positive": ConversationState.NEXT_STATE},
                data_collection=["field_to_collect"]
            ),
            # Add more stages...
        }
    
    def get_fallback_prompts(self) -> Dict[str, str]:
        return {
            "confusion": "Clarification prompt",
            "resistance": "Handling resistance prompt"
        }
    
    def process_stage_response(self, user_input: str, current_state: ConversationState, 
                             conversation_data: Dict) -> Tuple[ConversationState, Dict]:
        # Implement your state transition logic
        pass
```

### 3. Create the Persona Class

Create a class that extends `BasePersona`:

```python
class AlexSalesPersona(BasePersona):
    def __init__(self):
        config = PersonaConfig(
            name="Alex",
            role="Sales Representative",
            company="Your Company",
            tone="Friendly, enthusiastic",
            constraints=["Keep it brief", "Focus on value"],
            approach="Consultative",
            objective="Help customers find the right solution",
            initial_state=ConversationState.OPENING
        )
        
        # Initialize with your flow
        super().__init__(config, SalesFlow())
        
        # Set up initial conversation data
        self.conversation_data = {
            "customer_needs": [],
            "products_discussed": [],
            # Add your data fields
        }
```

### 4. Naming Convention

- File name: `lowercase_descriptive_name.py` (e.g., `emily_it_support.py`)
- Persona class: Must end with `Persona` (e.g., `EmilyITSupportPersona`)
- Flow class: Descriptive name + `Flow` (e.g., `ITSupportFlow`)

## Available Conversation States

Common states available in `ConversationState`:
- `OPENING` - Initial greeting
- `CLOSING` - Conversation wrap-up
- `REDIRECT` - Redirect to another person/department
- `ESCALATION` - Escalate to higher support
- `STATUS_ASSESSMENT` - Check current status
- `PROBLEM_SOLVING` - Address issues
- `VERIFICATION` - Verify solutions
- `DOCUMENTATION` - Document findings

You can use any combination of these states or add custom states to the enum.

## Testing Your Persona

After creating your persona:

1. The system will automatically discover it on next startup
2. It will appear in the persona selector in the UI
3. Test both structured and freeform conversation modes

## Best Practices

1. **Keep prompts concise** - Remember these might be used for voice interactions
2. **Handle edge cases** - Provide comprehensive fallback prompts
3. **Collect relevant data** - Use `data_collection` in StageConfig
4. **Clear state transitions** - Make the flow logical and intuitive
5. **Dynamic prompts** - Use callable prompts for context-aware responses