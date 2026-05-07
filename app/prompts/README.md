# Prompts Directory

This directory contains all conversation prompts for the chatbot personas. Prompts are organized by persona and loaded dynamically at runtime.

## Structure

```
prompts/
├── prompt_loader.py      # Prompt loading system
├── [persona_name]/       # Directory for each persona
│   ├── system.yaml      # System prompt
│   ├── stages.yaml      # Conversation stage prompts
│   ├── fallbacks.yaml   # Fallback prompts for edge cases
│   └── config.yaml      # Persona configuration (optional)
```

## File Formats

### system.yaml
Contains the system prompt that defines the persona's character:

```yaml
prompt: |
  You are [Name], [Role] for [Company].
  Your tone is [description].
  [Additional instructions...]
```

### stages.yaml
Contains prompts for each conversation stage:

```yaml
opening: |
  Your opening prompt here...

location_verification: |
  Your verification prompt here...

# Add more stages as needed
```

### fallbacks.yaml
Contains prompts for handling edge cases:

```yaml
confusion: |
  Clarification prompt...

resistance: |
  Handling resistance prompt...

technical_issues: |
  Technical difficulty prompt...
```

### config.yaml (optional)
Contains additional configuration for the persona:

```yaml
persona:
  name: PersonaName
  role: Their Role
  company: Company Name
  tone: Tone description
  constraints:
    - Constraint 1
    - Constraint 2
  approach: Approach description
  objective: Main objective

# Additional configuration like checklists, etc.
```

## Benefits

1. **Separation of Concerns**: Prompts are separate from code
2. **Easy Updates**: Change prompts without touching code
3. **Version Control**: Track prompt changes independently
4. **Multi-language Support**: Easy to add language variants
5. **A/B Testing**: Test different prompt versions
6. **Collaboration**: Non-developers can edit prompts

## Adding New Prompts

1. Create a new directory for your persona
2. Add the required YAML files
3. The system will automatically load them

## Template Variables

Prompts can include template variables using Python's format syntax:

```yaml
documentation_issues: |
  I've noted issues with: {issues}. You have 72 hours to address these items.
```

These will be filled in dynamically during conversation.