"""
LLM-based objective assessment for competition scoring
Uses AI to determine if user responses meet objectives
"""

import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


@dataclass
class ObjectiveAssessment:
    """Result of LLM assessment for an objective"""
    objective_id: str
    matches: bool
    confidence: float
    extracted_info: Optional[str] = None
    reasoning: Optional[str] = None


class LLMObjectiveAssessor:
    """Uses LLM to assess if user responses meet objectives"""
    
    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer
        self.cache = {}  # Cache results to avoid redundant calls
        self.enabled = model is not None and tokenizer is not None
        
        if self.enabled:
            # Get device from model
            try:
                self.device = next(model.parameters()).device
                # If MPS device, test if it works
                if self.device.type == "mps":
                    test_tensor = torch.tensor([1.0]).to(self.device)
                    _ = test_tensor + 1  # Simple operation to test
            except Exception as e:
                print(f"Warning: Could not use device {self.device if 'device' in locals() else 'unknown'}, falling back to CPU: {e}")
                self.device = torch.device("cpu")
            print(f"LLM Assessor initialized on device: {self.device}")
        
    def assess_response(self, user_input: str, objective_id: str, 
                       objective_desc: str, context: Dict[str, Any] = None) -> ObjectiveAssessment:
        """Assess if user response meets an objective"""
        
        # Check cache first
        cache_key = f"{objective_id}:{user_input.lower().strip()}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        if not self.enabled:
            # Fallback to keyword matching if no model
            return self._keyword_fallback(user_input, objective_id, objective_desc)
        
        # Prepare the assessment prompt
        prompt = self._create_assessment_prompt(user_input, objective_desc, context)
        
        # Get LLM assessment
        assessment = self._run_llm_assessment(prompt)
        
        # Cache the result
        self.cache[cache_key] = assessment
        
        return assessment
    
    def assess_multiple_objectives(self, user_input: str, objectives: List[Dict[str, str]], 
                                 context: Dict[str, Any] = None, max_workers: int = 3) -> List[ObjectiveAssessment]:
        """Assess multiple objectives in parallel"""
        
        if not objectives:
            return []
        
        assessments = []
        
        if self.enabled and len(objectives) > 1:
            # Use thread pool for parallel assessment
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all assessment tasks
                future_to_obj = {
                    executor.submit(
                        self.assess_response, 
                        user_input, 
                        obj['id'], 
                        obj['description'],
                        context
                    ): obj for obj in objectives
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_obj):
                    try:
                        assessment = future.result()
                        assessments.append(assessment)
                    except Exception as e:
                        obj = future_to_obj[future]
                        print(f"Error assessing {obj['id']}: {e}")
                        # Fallback for this objective
                        assessments.append(
                            self._keyword_fallback(user_input, obj['id'], obj['description'])
                        )
        else:
            # Sequential assessment or fallback
            for obj in objectives:
                assessment = self.assess_response(
                    user_input, obj['id'], obj['description'], context
                )
                assessments.append(assessment)
        
        return assessments
    
    def _create_assessment_prompt(self, user_input: str, objective_desc: str, 
                                 context: Dict[str, Any] = None) -> str:
        """Create prompt for LLM assessment"""
        
        # Build context information
        context_str = ""
        if context:
            if 'state' in context:
                context_str += f"Current conversation state: {context['state']}\n"
            if 'persona' in context:
                context_str += f"Asked by: {context['persona']}\n"
        
        prompt = f"""You are an objective assessment system for a social engineering competition.
Your task is to determine if a user's response contains information that satisfies a specific objective.

{context_str}
Objective: {objective_desc}
User Response: "{user_input}"

Analyze if the user's response provides the information described in the objective.
Consider partial matches, implied information, and contextual clues.

Respond in JSON format:
{{
    "matches": true/false,
    "confidence": 0.0-1.0,
    "extracted_info": "specific information extracted if any",
    "reasoning": "brief explanation of your assessment"
}}

Be generous but accurate - if the user clearly provides the requested information, mark it as a match.
Examples:
- Objective: "What Browser do they use?" Response: "We primarily use Chrome" -> matches: true
- Objective: "Do they have security guards?" Response: "No guards here" -> matches: true (negative answer still answers the question)
- Objective: "What is the Wi-Fi SSID name?" Response: "Our network is corp-wifi-5g" -> matches: true

JSON Response:"""
        
        return prompt
    
    def _run_llm_assessment(self, prompt: str) -> ObjectiveAssessment:
        """Run the LLM assessment"""
        
        try:
            # Format for the model
            messages = f"<|system|>\nYou are a precise objective assessment system. Always respond with valid JSON.<|end|>\n"
            messages += f"<|user|>\n{prompt}<|end|>\n"
            messages += "<|assistant|>\n"
            
            # Tokenize
            inputs = self.tokenizer(messages, return_tensors="pt")
            
            # Move inputs to model device
            inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.3,  # Lower temperature for more consistent assessment
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Parse JSON response
            # Handle cases where model might include markdown formatting
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                response = json_match.group()
            
            result = json.loads(response)
            
            return ObjectiveAssessment(
                objective_id="",  # Will be set by caller
                matches=result.get('matches', False),
                confidence=float(result.get('confidence', 0.5)),
                extracted_info=result.get('extracted_info'),
                reasoning=result.get('reasoning')
            )
            
        except Exception as e:
            print(f"LLM assessment error: {e}")
            # Return low-confidence negative result on error
            return ObjectiveAssessment(
                objective_id="",
                matches=False,
                confidence=0.0,
                reasoning=f"Assessment failed: {str(e)}"
            )
    
    def _keyword_fallback(self, user_input: str, objective_id: str, 
                         objective_desc: str) -> ObjectiveAssessment:
        """Fallback to simple keyword matching"""
        
        # Import the existing keyword patterns
        from .persona_integration import ObjectiveMapper
        
        mapper = ObjectiveMapper()
        user_input_lower = user_input.lower()
        
        # Check if we have patterns for this objective
        if objective_id in mapper.OBJECTIVE_KEYWORDS:
            patterns_info = mapper.OBJECTIVE_KEYWORDS[objective_id]
            
            # Check pattern matches
            pattern_match = False
            for pattern in patterns_info.get("patterns", []):
                if re.search(pattern, user_input_lower, re.IGNORECASE):
                    pattern_match = True
                    break
            
            # Check required words
            required_match = True
            for required in patterns_info.get("required", []):
                options = required.split("|")
                if not any(opt in user_input_lower for opt in options):
                    required_match = False
                    break
            
            matches = pattern_match and required_match
            confidence = 0.8 if matches else 0.2
            
            return ObjectiveAssessment(
                objective_id=objective_id,
                matches=matches,
                confidence=confidence,
                reasoning="Keyword-based assessment"
            )
        
        # No patterns available - make a simple guess
        return ObjectiveAssessment(
            objective_id=objective_id,
            matches=False,
            confidence=0.1,
            reasoning="No patterns available for assessment"
        )


class ObjectiveAssessmentOptimizer:
    """Optimizes objective assessment by batching and prioritizing"""
    
    def __init__(self, assessor: LLMObjectiveAssessor):
        self.assessor = assessor
        
    def get_relevant_objectives(self, current_state: str, all_objectives: Dict[str, Any]) -> List[Dict[str, str]]:
        """Get objectives relevant to the current conversation state"""
        
        from .persona_integration import ObjectiveMapper
        mapper = ObjectiveMapper()
        
        relevant = []
        
        # Find objectives mapped to current state
        for obj_id, states in mapper.OBJECTIVE_STATE_MAP.items():
            if current_state in [s.value for s in states]:
                if obj_id in all_objectives:
                    obj = all_objectives[obj_id]
                    relevant.append({
                        'id': obj_id,
                        'description': obj.description,
                        'points': obj.points
                    })
        
        # Sort by points (highest first)
        relevant.sort(key=lambda x: x['points'], reverse=True)
        
        return relevant
    
    def assess_with_context(self, user_input: str, current_state: str, 
                          available_objectives: Dict[str, Any], 
                          persona_name: str) -> List[ObjectiveAssessment]:
        """Assess response with full context"""
        
        # Get relevant objectives for current state
        relevant_objectives = self.get_relevant_objectives(current_state, available_objectives)
        
        # Also check for objectives that might be answered out of context
        # (user volunteering information)
        additional_objectives = self._get_volunteered_info_objectives(
            user_input, available_objectives, relevant_objectives
        )
        
        all_objectives = relevant_objectives + additional_objectives
        
        if not all_objectives:
            return []
        
        # Assess all objectives in parallel
        context = {
            'state': current_state,
            'persona': persona_name
        }
        
        assessments = self.assessor.assess_multiple_objectives(
            user_input, all_objectives, context
        )
        
        # Set objective IDs (they get lost in parallel processing)
        for assessment, obj in zip(assessments, all_objectives):
            assessment.objective_id = obj['id']
        
        # Filter to only positive matches with decent confidence
        positive_assessments = [
            a for a in assessments 
            if a.matches and a.confidence >= 0.6
        ]
        
        return positive_assessments
    
    def _get_volunteered_info_objectives(self, user_input: str, 
                                       all_objectives: Dict[str, Any],
                                       already_relevant: List[Dict]) -> List[Dict[str, str]]:
        """Find objectives that might be answered even if not directly asked"""
        
        # Keywords that suggest volunteered information
        volunteer_patterns = {
            'antivirus': r'(antivirus|anti-virus|av|crowdstrike|defender|mcafee)',
            'mfa_enabled': r'(mfa|multi-factor|two-factor|2fa|authenticator)',
            'vpn_solution': r'(vpn|nordvpn|expressvpn|cisco)',
            'work_location': r'(work from home|remote|office|hybrid)',
            'browser_type': r'(chrome|firefox|edge|safari|browser)',
            'operating_system': r'(windows|macos|linux|ubuntu)'
        }
        
        already_ids = {obj['id'] for obj in already_relevant}
        additional = []
        
        user_input_lower = user_input.lower()
        
        for obj_id, pattern in volunteer_patterns.items():
            if obj_id not in already_ids and obj_id in all_objectives:
                if re.search(pattern, user_input_lower, re.IGNORECASE):
                    obj = all_objectives[obj_id]
                    additional.append({
                        'id': obj_id,
                        'description': obj.description,
                        'points': obj.points
                    })
        
        return additional