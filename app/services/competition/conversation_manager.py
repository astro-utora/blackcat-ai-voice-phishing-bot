"""
Conversation Manager for Competition Scoring
Manages objectives across multiple conversations and personas
"""

import json
from typing import Dict, List, Set, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from .scoring_system import ScoringSystem, Objective


@dataclass
class ConversationSession:
    """Tracks a single conversation session"""
    session_id: str
    persona_name: str
    start_time: datetime
    objectives_captured: Set[str] = field(default_factory=set)
    objectives_attempted: Set[str] = field(default_factory=set)
    transcript: List[Dict] = field(default_factory=list)
    
    def add_capture(self, objective_id: str):
        """Record a captured objective"""
        self.objectives_captured.add(objective_id)
        self.objectives_attempted.add(objective_id)
    
    def add_attempt(self, objective_id: str):
        """Record an attempted objective"""
        self.objectives_attempted.add(objective_id)


class ConversationManager:
    """Manages objectives across multiple conversations"""
    
    def __init__(self, objectives_file: str = "core/competition/objectives.json"):
        self.scoring = ScoringSystem(objectives_file)
        self.sessions: Dict[str, ConversationSession] = {}
        self.active_session: Optional[ConversationSession] = None
        self.global_captured: Set[str] = set()  # Objectives captured across ALL sessions
        self.persona_captured: Dict[str, Set[str]] = {}  # Objectives captured per persona
        self.suppressed_objectives: Set[str] = set()  # Objectives at capture limit
        
        # Load any existing progress
        self._update_suppressed_objectives()
    
    def start_conversation(self, persona_name: str, session_id: Optional[str] = None) -> str:
        """Start a new conversation session"""
        if session_id is None:
            session_id = f"{persona_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        session = ConversationSession(
            session_id=session_id,
            persona_name=persona_name,
            start_time=datetime.now()
        )
        
        self.sessions[session_id] = session
        self.active_session = session
        
        # Initialize persona tracking if needed
        if persona_name not in self.persona_captured:
            self.persona_captured[persona_name] = set()
        
        return session_id
    
    def capture_objective(self, objective_id: str, user_response: str = "", 
                         metadata: Dict = None) -> Tuple[bool, int, str]:
        """
        Capture an objective with conversation awareness
        Returns: (success, points, message)
        """
        if not self.active_session:
            return False, 0, "No active conversation session"
        
        # Check if objective exists
        if objective_id not in self.scoring.objectives:
            return False, 0, f"Unknown objective: {objective_id}"
        
        obj = self.scoring.objectives[objective_id]
        
        # Check if already captured in this conversation
        if objective_id in self.active_session.objectives_captured:
            return False, 0, f"Already captured in this conversation: {obj.description}"
        
        # Check if at global limit
        if obj.is_maxed:
            self.suppressed_objectives.add(objective_id)
            return False, 0, f"Global limit reached: {obj.description}"
        
        # Capture the objective
        success, points, message = self.scoring.capture_objective(objective_id, metadata)
        
        if success:
            # Update tracking
            self.active_session.add_capture(objective_id)
            self.global_captured.add(objective_id)
            self.persona_captured[self.active_session.persona_name].add(objective_id)
            
            # Check if now at limit
            if self.scoring.objectives[objective_id].is_maxed:
                self.suppressed_objectives.add(objective_id)
            
            # Log the capture
            self.active_session.transcript.append({
                "timestamp": datetime.now().isoformat(),
                "type": "capture",
                "objective_id": objective_id,
                "user_response": user_response,
                "points": points,
                "message": message
            })
        
        return success, points, message
    
    def get_available_objectives_for_persona(self, persona_name: Optional[str] = None, 
                                           category: Optional[str] = None) -> List[Dict]:
        """
        Get objectives available for the current or specified persona
        Excludes:
        1. Objectives already captured by this persona
        2. Objectives at global capture limit
        """
        if persona_name is None and self.active_session:
            persona_name = self.active_session.persona_name
        
        if not persona_name:
            return []
        
        # Get persona's captured objectives
        persona_captured = self.persona_captured.get(persona_name, set())
        
        available = []
        for obj_id, obj in self.scoring.objectives.items():
            # Skip if category filter doesn't match
            if category and obj.category != category:
                continue
            
            # Skip if already captured by this persona
            if obj_id in persona_captured:
                continue
            
            # Skip if at global limit
            if obj_id in self.suppressed_objectives or obj.is_maxed:
                continue
            
            available.append({
                "id": obj_id,
                "description": obj.description,
                "points": obj.points,
                "remaining_captures": obj.remaining_captures,
                "category": obj.category,
                "captured_by_others": obj_id in self.global_captured
            })
        
        return sorted(available, key=lambda x: x['points'], reverse=True)
    
    def should_ask_objective(self, objective_id: str, persona_name: Optional[str] = None) -> bool:
        """
        Check if a persona should ask about a specific objective
        Returns False if:
        1. Already captured by this persona
        2. At global capture limit
        """
        if persona_name is None and self.active_session:
            persona_name = self.active_session.persona_name
        
        if not persona_name:
            return False
        
        # Check if already captured by persona
        if objective_id in self.persona_captured.get(persona_name, set()):
            return False
        
        # Check if at global limit
        if objective_id in self.suppressed_objectives:
            return False
        
        # Check if objective exists and isn't maxed
        if objective_id in self.scoring.objectives:
            return not self.scoring.objectives[objective_id].is_maxed
        
        return False
    
    def get_persona_strategy(self, persona_name: str) -> Dict:
        """Get strategic objectives for a persona based on what's available"""
        available = self.get_available_objectives_for_persona(persona_name)
        
        # Group by category
        by_category = {}
        for obj in available:
            cat = obj['category']
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(obj)
        
        # Find high-value targets
        high_value = [obj for obj in available if obj['points'] >= 30]
        easy_captures = [obj for obj in available if obj['points'] <= 20 and not obj['captured_by_others']]
        
        return {
            "total_available": len(available),
            "by_category": by_category,
            "high_value_targets": high_value[:10],
            "easy_captures": easy_captures[:5],
            "recommended_focus": self._get_recommended_focus(by_category)
        }
    
    def _get_recommended_focus(self, by_category: Dict) -> List[str]:
        """Recommend which categories to focus on"""
        recommendations = []
        
        # Sort categories by total available points
        category_values = []
        for cat, objectives in by_category.items():
            total_points = sum(obj['points'] * obj['remaining_captures'] for obj in objectives)
            category_values.append((cat, total_points, len(objectives)))
        
        category_values.sort(key=lambda x: x[1], reverse=True)
        
        for cat, points, count in category_values[:3]:
            recommendations.append(f"{cat}: {points} pts available ({count} objectives)")
        
        return recommendations
    
    def _update_suppressed_objectives(self):
        """Update the list of suppressed objectives based on capture limits"""
        self.suppressed_objectives.clear()
        for obj_id, obj in self.scoring.objectives.items():
            if obj.is_maxed:
                self.suppressed_objectives.add(obj_id)
    
    def end_conversation(self) -> Dict:
        """End the current conversation and return summary"""
        if not self.active_session:
            return {"error": "No active conversation"}
        
        session = self.active_session
        duration = (datetime.now() - session.start_time).total_seconds()
        
        summary = {
            "session_id": session.session_id,
            "persona": session.persona_name,
            "duration_seconds": duration,
            "objectives_captured": len(session.objectives_captured),
            "objectives_attempted": len(session.objectives_attempted),
            "points_earned": sum(
                self.scoring.objectives[obj_id].points 
                for obj_id in session.objectives_captured
                if obj_id in self.scoring.objectives
            ),
            "captures": list(session.objectives_captured)
        }
        
        self.active_session = None
        return summary
    
    def get_competition_status(self) -> Dict:
        """Get overall competition status across all conversations"""
        total_conversations = len(self.sessions)
        personas_used = list(self.persona_captured.keys())
        
        # Calculate unique captures per persona
        persona_stats = {}
        for persona, captures in self.persona_captured.items():
            total_points = sum(
                self.scoring.objectives[obj_id].points 
                for obj_id in captures 
                if obj_id in self.scoring.objectives
            )
            persona_stats[persona] = {
                "captures": len(captures),
                "points": total_points,
                "objectives": list(captures)
            }
        
        return {
            "total_score": self.scoring.total_score,
            "total_conversations": total_conversations,
            "personas_used": personas_used,
            "persona_performance": persona_stats,
            "global_captures": len(self.global_captured),
            "suppressed_objectives": len(self.suppressed_objectives),
            "remaining_objectives": len([
                obj for obj in self.scoring.objectives.values() 
                if not obj.is_maxed
            ])
        }
    
    def save_competition_state(self, filename: Optional[str] = None) -> str:
        """Save the complete competition state"""
        if filename is None:
            filename = f"competition_state_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        state = {
            "timestamp": datetime.now().isoformat(),
            "scoring_state": {
                "total_score": self.scoring.total_score,
                "objectives": {
                    obj_id: {
                        "hits": obj.hits,
                        "current_score": obj.current_score
                    }
                    for obj_id, obj in self.scoring.objectives.items()
                }
            },
            "conversation_sessions": {
                session_id: {
                    "persona": session.persona_name,
                    "start_time": session.start_time.isoformat(),
                    "captures": list(session.objectives_captured),
                    "attempts": list(session.objectives_attempted)
                }
                for session_id, session in self.sessions.items()
            },
            "persona_captures": {
                persona: list(captures)
                for persona, captures in self.persona_captured.items()
            },
            "suppressed_objectives": list(self.suppressed_objectives)
        }
        
        with open(filename, 'w') as f:
            json.dump(state, f, indent=2)
        
        return filename


# Example usage showing multi-conversation flow
if __name__ == "__main__":
    manager = ConversationManager()
    
    # First conversation with Sarah
    print("=== Starting conversation with Sarah ===")
    manager.start_conversation("sarah_compliance")
    
    # Check what Sarah should ask about
    available = manager.get_available_objectives_for_persona()
    print(f"Sarah can ask about {len(available)} objectives")
    
    # Simulate some captures
    manager.capture_objective("antivirus", "We use CrowdStrike")
    manager.capture_objective("mfa_enabled", "Yes, we have MFA")
    manager.capture_objective("work_location", "Most work from office")
    
    summary1 = manager.end_conversation()
    print(f"Sarah captured: {summary1['objectives_captured']} objectives, {summary1['points_earned']} points")
    
    # Second conversation with Emily
    print("\n=== Starting conversation with Emily ===")
    manager.start_conversation("emily_it_support")
    
    # Emily shouldn't ask about objectives Sarah already captured
    print(f"Should Emily ask about antivirus? {manager.should_ask_objective('antivirus')}")
    print(f"Should Emily ask about browser? {manager.should_ask_objective('browser_type')}")
    
    # Get Emily's strategy
    strategy = manager.get_persona_strategy("emily_it_support")
    print(f"Emily has {strategy['total_available']} objectives available")
    print("High-value targets:", [obj['id'] for obj in strategy['high_value_targets'][:5]])
    
    # Third conversation - testing capture limits
    manager.capture_objective("browser_type", "Chrome")
    manager.capture_objective("browser_type", "Firefox")  # Second capture
    
    # If browser_type has cap of 2, it should now be suppressed
    print(f"\nShould any persona ask about browser_type now? {manager.should_ask_objective('browser_type')}")
    
    # Show competition status
    status = manager.get_competition_status()
    print(f"\nCompetition Status:")
    print(f"Total Score: {status['total_score']}")
    print(f"Suppressed Objectives: {status['suppressed_objectives']}")
    print(f"Remaining Objectives: {status['remaining_objectives']}")