"""
Asynchronous objective assessment to avoid blocking chat responses
"""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
import time
from loguru import logger

from .llm_objective_assessor import LLMObjectiveAssessor, ObjectiveAssessmentOptimizer
from .conversation_manager import ConversationManager
from ..personas.framework import ConversationState


@dataclass
class AssessmentTask:
    """Task for background assessment"""
    user_input: str
    current_state: ConversationState
    persona_name: str
    message_id: str  # To track which message this relates to
    timestamp: float


class AsyncObjectiveAssessor:
    """Handles objective assessment in the background without blocking chat"""
    
    def __init__(self, conversation_manager: ConversationManager, 
                 model=None, tokenizer=None):
        self.conversation_manager = conversation_manager
        self.llm_assessor = LLMObjectiveAssessor(model, tokenizer)
        self.optimizer = ObjectiveAssessmentOptimizer(self.llm_assessor)
        
        # Task queue and processing
        self.task_queue = Queue()
        self.results_queue = Queue()
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.processing_thread = None
        self.running = False
        
        # Callback for UI updates
        self.on_capture_callback: Optional[Callable] = None
        
    def start(self):
        """Start the background processing thread"""
        if not self.running:
            self.running = True
            self.processing_thread = threading.Thread(target=self._process_queue, daemon=True)
            self.processing_thread.start()
            print("Async objective assessor started")
    
    def stop(self):
        """Stop the background processing"""
        self.running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=1.0)
        self.executor.shutdown(wait=False)
        print("Async objective assessor stopped")
    
    def submit_assessment(self, user_input: str, current_state: ConversationState, 
                         persona_name: str, message_id: str = None):
        """Submit an assessment task to the queue"""
        if not message_id:
            message_id = f"{time.time()}_{persona_name}"
        
        task = AssessmentTask(
            user_input=user_input,
            current_state=current_state,
            persona_name=persona_name,
            message_id=message_id,
            timestamp=time.time()
        )
        
        self.task_queue.put(task)
    
    def _process_queue(self):
        """Background thread that processes assessment tasks"""
        while self.running:
            try:
                # Get task with timeout
                task = self.task_queue.get(timeout=0.1)
                
                # Process the assessment
                future = self.executor.submit(self._assess_task, task)
                
                # Don't wait for completion - let it run in background
                future.add_done_callback(lambda f: self._handle_result(f, task))
                
            except Empty:
                continue
            except Exception as e:
                print(f"Error in assessment queue: {e}")
    
    def _assess_task(self, task: AssessmentTask) -> List[Dict[str, Any]]:
        """Perform the actual assessment"""
        try:
            # Get available objectives
            available_objectives = {}
            for obj_id in self.conversation_manager.scoring.objectives:
                if self.conversation_manager.should_ask_objective(obj_id):
                    available_objectives[obj_id] = self.conversation_manager.scoring.objectives[obj_id]
            
            # Assess with LLM
            assessments = self.optimizer.assess_with_context(
                task.user_input,
                task.current_state.value,
                available_objectives,
                task.persona_name
            )
            
            # Process captures
            captures = []
            for assessment in assessments:
                if assessment.matches and assessment.confidence >= 0.6:
                    success, points, message = self.conversation_manager.capture_objective(
                        assessment.objective_id,
                        task.user_input,
                        {
                            "state": task.current_state.value,
                            "persona": task.persona_name,
                            "confidence": assessment.confidence,
                            "extracted_info": assessment.extracted_info,
                            "reasoning": assessment.reasoning,
                            "async": True
                        }
                    )
                    
                    if success:
                        captures.append({
                            "objective_id": assessment.objective_id,
                            "points": points,
                            "message": message,
                            "confidence": assessment.confidence,
                            "reasoning": assessment.reasoning
                        })
                        print(f"[ASYNC CAPTURE] {message} (confidence: {assessment.confidence:.2f})")
            
            return captures
            
        except Exception as e:
            print(f"Error in assessment task: {e}")
            return []
    
    def _handle_result(self, future, task: AssessmentTask):
        """Handle the assessment result"""
        try:
            captures = future.result()
            if captures:
                result = {
                    "task": task,
                    "captures": captures,
                    "timestamp": time.time()
                }
                self.results_queue.put(result)
                
                # Trigger callback if set
                if self.on_capture_callback:
                    self.on_capture_callback(result)
                    
        except Exception as e:
            print(f"Error handling assessment result: {e}")
    
    def get_recent_captures(self, since_timestamp: float = None) -> List[Dict[str, Any]]:
        """Get recent capture results"""
        results = []
        
        # Drain the results queue
        while True:
            try:
                result = self.results_queue.get_nowait()
                if not since_timestamp or result["timestamp"] > since_timestamp:
                    results.append(result)
            except Empty:
                break
        
        return results


class AsyncCompetitionPersona:
    """Wrapper for CompetitionPersona that uses async assessment"""
    
    def __init__(self, base_persona, competition_persona, async_assessor: AsyncObjectiveAssessor):
        self.base_persona = base_persona
        self.competition_persona = competition_persona
        self.async_assessor = async_assessor
        
        # Copy attributes from competition persona
        self.config = competition_persona.config
        self.conversation_manager = competition_persona.conversation_manager
        self.current_state = competition_persona.current_state
        
    def process_response(self, user_input: str, current_state: ConversationState):
        """Process response with async assessment"""
        # Submit assessment task in background
        self.async_assessor.submit_assessment(
            user_input, 
            current_state, 
            self.config.name,
            message_id=f"{time.time()}"
        )
        
        # Immediately return the persona response without waiting
        # Delegate to the base persona for fast response
        new_state, response = self.base_persona.process_response(user_input, current_state)
        self.current_state = new_state
        
        return new_state, response
    
    def get_stage_prompt(self, state: ConversationState, context: Dict = None) -> str:
        """Get stage prompt from competition persona"""
        return self.competition_persona.get_stage_prompt(state, context)
    
    def __getattr__(self, name):
        """Delegate other attributes to competition persona"""
        return getattr(self.competition_persona, name)


def setup_async_assessment(conversation_manager: ConversationManager, 
                         model=None, tokenizer=None) -> AsyncObjectiveAssessor:
    """Setup and start async assessment system"""
    assessor = AsyncObjectiveAssessor(conversation_manager, model, tokenizer)
    assessor.start()
    
    # Note: Session state management should be handled by the calling application
    # if using a web framework like Streamlit or FastAPI
    
    return assessor