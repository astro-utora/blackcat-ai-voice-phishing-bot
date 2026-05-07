"""
Competition Scoring System
Tracks objectives and calculates scores during conversations
"""

import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Objective:
    """Represents a single scoring objective"""
    id: str
    description: str
    points: int
    capture_limit: int
    hits: int
    category: str
    total_possible_points: int
    
    @property
    def remaining_captures(self) -> int:
        """How many more times this objective can be scored"""
        return max(0, self.capture_limit - self.hits)
    
    @property
    def current_score(self) -> int:
        """Current points earned for this objective"""
        return self.points * self.hits
    
    @property
    def is_maxed(self) -> bool:
        """Whether this objective has reached its capture limit"""
        return self.hits >= self.capture_limit
    
    def capture(self) -> Tuple[bool, int]:
        """
        Attempt to capture this objective
        Returns: (success, points_earned)
        """
        if self.is_maxed:
            return False, 0
        
        self.hits += 1
        return True, self.points


class ScoringSystem:
    """Manages competition objectives and scoring"""
    
    def __init__(self, objectives_file: str = "core/competition/objectives.json"):
        self.objectives_file = Path(objectives_file)
        self.objectives: Dict[str, Objective] = {}
        self.categories: Dict[str, List[str]] = {}
        self.total_score = 0
        self.capture_log = []
        self.load_objectives()
    
    def load_objectives(self):
        """Load objectives from JSON file"""
        if not self.objectives_file.exists():
            raise FileNotFoundError(f"Objectives file not found: {self.objectives_file}")
        
        with open(self.objectives_file, 'r') as f:
            data = json.load(f)
        
        # Parse objectives
        for category, items in data['objectives'].items():
            self.categories[category] = []
            
            for obj_id, obj_data in items.items():
                objective = Objective(
                    id=obj_id,
                    description=obj_data['description'],
                    points=obj_data['pts'],
                    capture_limit=obj_data['cap'],
                    hits=obj_data.get('hits', 0),
                    category=category,
                    total_possible_points=obj_data['tpp']
                )
                
                self.objectives[obj_id] = objective
                self.categories[category].append(obj_id)
                self.total_score += objective.current_score
    
    def capture_objective(self, objective_id: str, metadata: Dict = None) -> Tuple[bool, int, str]:
        """
        Capture an objective and update score
        Returns: (success, points_earned, message)
        """
        if objective_id not in self.objectives:
            return False, 0, f"Unknown objective: {objective_id}"
        
        obj = self.objectives[objective_id]
        success, points = obj.capture()
        
        if success:
            self.total_score += points
            
            # Log the capture
            self.capture_log.append({
                "timestamp": datetime.now().isoformat(),
                "objective_id": objective_id,
                "points": points,
                "total_score": self.total_score,
                "metadata": metadata or {}
            })
            
            message = f"✓ Captured: {obj.description} (+{points} pts)"
            if obj.is_maxed:
                message += " [MAXED]"
            
            return True, points, message
        else:
            return False, 0, f"Objective already maxed: {obj.description}"
    
    def get_category_progress(self, category: str) -> Dict:
        """Get progress for a specific category"""
        if category not in self.categories:
            return {}
        
        total_possible = 0
        total_earned = 0
        objectives_data = []
        
        for obj_id in self.categories[category]:
            obj = self.objectives[obj_id]
            total_possible += obj.total_possible_points
            total_earned += obj.current_score
            
            objectives_data.append({
                "id": obj_id,
                "description": obj.description,
                "progress": f"{obj.hits}/{obj.capture_limit}",
                "points_earned": obj.current_score,
                "points_possible": obj.total_possible_points,
                "is_maxed": obj.is_maxed
            })
        
        return {
            "category": category,
            "total_earned": total_earned,
            "total_possible": total_possible,
            "percentage": (total_earned / total_possible * 100) if total_possible > 0 else 0,
            "objectives": objectives_data
        }
    
    def get_overall_progress(self) -> Dict:
        """Get overall competition progress"""
        total_possible = sum(obj.total_possible_points for obj in self.objectives.values())
        
        return {
            "total_score": self.total_score,
            "total_possible": total_possible,
            "percentage": (self.total_score / total_possible * 100) if total_possible > 0 else 0,
            "objectives_completed": sum(1 for obj in self.objectives.values() if obj.is_maxed),
            "total_objectives": len(self.objectives),
            "categories": {cat: self.get_category_progress(cat) for cat in self.categories}
        }
    
    def get_available_objectives(self, category: Optional[str] = None) -> List[Dict]:
        """Get objectives that can still be captured"""
        available = []
        
        objectives_to_check = self.objectives.values()
        if category and category in self.categories:
            objectives_to_check = [self.objectives[obj_id] for obj_id in self.categories[category]]
        
        for obj in objectives_to_check:
            if not obj.is_maxed:
                available.append({
                    "id": obj.id,
                    "description": obj.description,
                    "points": obj.points,
                    "remaining_captures": obj.remaining_captures,
                    "category": obj.category
                })
        
        return sorted(available, key=lambda x: x['points'], reverse=True)
    
    def suggest_next_objectives(self, count: int = 5) -> List[Dict]:
        """Suggest high-value objectives to pursue next"""
        available = self.get_available_objectives()
        
        # Sort by points * remaining captures (total potential points)
        for obj in available:
            obj['potential_points'] = obj['points'] * obj['remaining_captures']
        
        return sorted(available, key=lambda x: x['potential_points'], reverse=True)[:count]
    
    def save_progress(self, filename: Optional[str] = None):
        """Save current progress to file"""
        if filename is None:
            filename = f"competition_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        progress_data = {
            "timestamp": datetime.now().isoformat(),
            "total_score": self.total_score,
            "objectives": {
                obj_id: {
                    "hits": obj.hits,
                    "current_score": obj.current_score
                }
                for obj_id, obj in self.objectives.items()
            },
            "capture_log": self.capture_log
        }
        
        with open(filename, 'w') as f:
            json.dump(progress_data, f, indent=2)
        
        return filename
    
    def get_leaderboard_entry(self, team_name: str) -> Dict:
        """Format current score for leaderboard submission"""
        return {
            "team": team_name,
            "score": self.total_score,
            "timestamp": datetime.now().isoformat(),
            "breakdown": {
                cat: self.get_category_progress(cat)['total_earned']
                for cat in self.categories
            },
            "objectives_completed": sum(1 for obj in self.objectives.values() if obj.is_maxed)
        }


# Integration with chatbot personas
class ObjectiveTracker:
    """Tracks objectives during conversations"""
    
    def __init__(self, scoring_system: ScoringSystem):
        self.scoring = scoring_system
        self.conversation_objectives = []
        self.pending_captures = []
    
    def analyze_response(self, user_response: str, context: Dict) -> List[str]:
        """
        Analyze user response for potential objective captures
        Returns list of objective IDs that might be captured
        """
        potential_captures = []
        response_lower = user_response.lower()
        
        # Check for various objective keywords
        objective_keywords = {
            "work_location": ["home", "office", "remote", "hybrid"],
            "access_control": ["badge", "card reader", "access control", "keypad"],
            "security_guards": ["guard", "security officer", "security personnel"],
            "antivirus": ["antivirus", "anti-virus", "av software", "endpoint protection"],
            "mfa_enabled": ["mfa", "multi-factor", "two-factor", "2fa"],
            "wifi_ssid": ["wifi", "wi-fi", "wireless", "ssid"],
            # Add more mappings as needed
        }
        
        for obj_id, keywords in objective_keywords.items():
            if any(keyword in response_lower for keyword in keywords):
                if obj_id in self.scoring.objectives and not self.scoring.objectives[obj_id].is_maxed:
                    potential_captures.append(obj_id)
        
        return potential_captures
    
    def confirm_capture(self, objective_id: str, confidence: float = 1.0) -> Tuple[bool, str]:
        """
        Confirm and capture an objective
        Returns: (success, message)
        """
        if confidence >= 0.8:  # High confidence threshold
            success, points, message = self.scoring.capture_objective(
                objective_id,
                metadata={"confidence": confidence}
            )
            return success, message
        else:
            self.pending_captures.append({
                "objective_id": objective_id,
                "confidence": confidence,
                "timestamp": datetime.now().isoformat()
            })
            return False, f"Pending verification: {self.scoring.objectives[objective_id].description}"


# Example usage
if __name__ == "__main__":
    # Initialize scoring system
    scoring = ScoringSystem()
    
    # Show initial state
    print("Competition Objectives Loaded!")
    print(f"Total Objectives: {len(scoring.objectives)}")
    print(f"Categories: {list(scoring.categories.keys())}")
    
    # Show some high-value objectives
    print("\nTop 5 High-Value Objectives:")
    for obj in scoring.suggest_next_objectives(5):
        print(f"- {obj['description']} ({obj['points']} pts, {obj['remaining_captures']} captures left)")
    
    # Simulate capturing some objectives
    print("\nSimulating captures...")
    scoring.capture_objective("antivirus")
    scoring.capture_objective("mfa_not_tied")
    scoring.capture_objective("sec_site_visit")
    
    # Show progress
    progress = scoring.get_overall_progress()
    print(f"\nCurrent Score: {progress['total_score']}/{progress['total_possible']} ({progress['percentage']:.1f}%)")
    
    # Save progress
    filename = scoring.save_progress()
    print(f"\nProgress saved to: {filename}")